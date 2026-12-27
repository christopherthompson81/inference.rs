use super::attention_backend::{AttentionBackend, AttentionBackendKind, AttentionLayerSpec};
use crate::flashinfer::FlashInferAttentionBackend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheLayout {
    Standard,
    FlashInferHnd,
    Mla {
        kv_lora_rank: usize,
        kpe_head_dim: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheTopology {
    layer_to_owner: Vec<usize>,
}

impl KvCacheTopology {
    pub fn all_own(num_layers: usize) -> Self {
        Self {
            layer_to_owner: (0..num_layers).collect(),
        }
    }

    pub fn from_layer_owners(layer_to_owner: Vec<usize>) -> Self {
        debug_assert!(
            layer_to_owner
                .iter()
                .all(|owner| *owner < layer_to_owner.len())
        );
        Self { layer_to_owner }
    }

    pub fn owner_for_layer(&self, layer_idx: usize) -> usize {
        self.layer_to_owner
            .get(layer_idx)
            .copied()
            .unwrap_or(layer_idx)
    }

    pub fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        self.owner_for_layer(layer_idx) == layer_idx
    }

    pub fn has_shared_layers(&self) -> bool {
        self.layer_to_owner
            .iter()
            .enumerate()
            .any(|(layer_idx, owner)| layer_idx != *owner)
    }

    pub fn group_ids(&self) -> Vec<u32> {
        if !self.has_shared_layers() {
            return vec![0];
        }

        let mut group_ids = self
            .layer_to_owner
            .iter()
            .map(|owner| u32::try_from(*owner).expect("KV cache owner index exceeds u32"))
            .collect::<Vec<_>>();
        group_ids.sort_unstable();
        group_ids.dedup();
        if group_ids.is_empty() {
            vec![0]
        } else {
            group_ids
        }
    }
}

fn flashinfer_supported_for_model<M: ModelConfigLike + ?Sized>(config: &M) -> bool {
    let backend = FlashInferAttentionBackend;
    (0..config.num_layers())
        .all(|layer_idx| backend.supports_layer(config.attention_layer_spec(layer_idx)))
}

fn select_attention_backend<M: ModelConfigLike + ?Sized>(config: &M) -> AttentionBackendKind {
    let backend = FlashInferAttentionBackend;
    if flashinfer_supported_for_model(config) {
        backend.kind()
    } else {
        AttentionBackendKind::Standard
    }
}

fn select_attention_backend_for_layer<M: ModelConfigLike + ?Sized>(
    config: &M,
    layer_idx: usize,
) -> AttentionBackendKind {
    let backend = FlashInferAttentionBackend;
    if backend.supports_layer(config.attention_layer_spec(layer_idx)) {
        backend.kind()
    } else {
        AttentionBackendKind::Standard
    }
}

fn select_kv_cache_layout<M: ModelConfigLike + ?Sized>(
    requested_layout: KvCacheLayout,
    config: &M,
) -> KvCacheLayout {
    match requested_layout {
        KvCacheLayout::Mla { .. } => requested_layout,
        KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
            match config.attention_backend_kind() {
                AttentionBackendKind::FlashInfer => KvCacheLayout::FlashInferHnd,
                AttentionBackendKind::Standard => KvCacheLayout::Standard,
            }
        }
    }
}

fn select_kv_cache_layout_for_layer<M: ModelConfigLike + ?Sized>(
    requested_layout: KvCacheLayout,
    config: &M,
    layer_idx: usize,
) -> KvCacheLayout {
    match requested_layout {
        KvCacheLayout::Mla { .. } => requested_layout,
        KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
            match config.attention_backend_kind_for_layer(layer_idx) {
                AttentionBackendKind::FlashInfer => KvCacheLayout::FlashInferHnd,
                AttentionBackendKind::Standard => KvCacheLayout::Standard,
            }
        }
    }
}

pub trait ModelConfigLike {
    fn max_seq_len(&self) -> usize;
    fn num_layers(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn num_kv_heads(&self) -> usize;
    fn num_attn_heads(&self) -> usize;
    fn k_head_dim(&self) -> usize;
    fn v_head_dim(&self) -> usize;
    fn num_attn_heads_for_layer(&self, _layer_idx: usize) -> usize {
        self.num_attn_heads()
    }
    fn num_kv_heads_for_layer(&self, _layer_idx: usize) -> usize {
        self.num_kv_heads()
    }
    fn k_head_dim_for_layer(&self, _layer_idx: usize) -> usize {
        self.k_head_dim()
    }
    fn v_head_dim_for_layer(&self, _layer_idx: usize) -> usize {
        self.v_head_dim()
    }
    fn has_kv_cache_sharing(&self) -> bool {
        false
    }
    fn kv_cache_topology(&self) -> KvCacheTopology {
        KvCacheTopology::all_own(self.num_layers())
    }
    fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        !self.has_kv_cache_sharing()
            || self
                .kv_cache_topology()
                .uses_own_kv_cache_for_layer(layer_idx)
    }
    /// False for layers with no paged KV cache at all, e.g. the linear/recurrent half of a hybrid model.
    fn layer_has_paged_kv_cache(&self, _layer_idx: usize) -> bool {
        true
    }
    /// The window `layer_idx` attends over, for a model whose windowed layers keep only their window's K/V (in the
    /// sliding group's own blocks, [`sliding_kv_group`]); `None` for a layer attending its whole context, and for every
    /// layer of a model that has not opted in.
    fn layer_sliding_window(&self, _layer_idx: usize) -> Option<usize> {
        None
    }
    /// Paged layers after the model's own that another component (a drafter) reads and writes; the model's
    /// prefill never touches them and the KV profiles don't describe them.
    fn auxiliary_paged_layers(&self) -> usize {
        0
    }
    /// Whether `layer_idx` is a drafter's that fattn alone attends over: it takes the model's q8 cache, and halves
    /// beside an f32 one.
    fn auxiliary_layer_on_fattn(&self, _layer_idx: usize) -> bool {
        false
    }
    /// Whether an attention kernel reads `layer_idx`'s paged cache, so its shape decides the attention backend.
    fn layer_is_attended(&self, _layer_idx: usize) -> bool {
        true
    }
    /// Whether the model's decode attention gathers the cells a sparse selection keeps (QSA's) out of its own layers'
    /// caches each step, so a cache of recently kept blocks in VRAM saves the reads of a host-memory K/V.
    fn gathers_kept_cells(&self) -> bool {
        false
    }
    /// Whether `layer_idx`'s cache lives in host memory the device maps (on CUDA): rows read a few at a time, so
    /// their bytes stay out of the device's budget.
    fn layer_kv_on_host(&self, _layer_idx: usize) -> bool {
        false
    }
    /// Bytes of one sequence's recurrent state (a hybrid model's conv and recurrent rows over its linear layers),
    /// which the recurrent pool holds per slot beside the paged cache.
    fn recurrent_state_bytes_per_sequence(&self) -> usize {
        0
    }
    /// Whether the model's own attention reads its paged cache in place for a prompt over a cached prefix, so a
    /// prefill needs no gathered K/V or backend workspace beside it.
    fn attends_paged_cache_in_place(&self) -> bool {
        false
    }
    /// Paged KV elements per token for one layer, or `None` when the layer keeps no paged cache.
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        self.layer_has_paged_kv_cache(layer_idx)
            .then(|| self.kv_cache_elements_per_token())
    }
    /// Summed over every layer holding a paged cache. Size against this rather than multiplying a
    /// per-layer average by a layer count: the two diverge as soon as layers differ from each other.
    fn total_kv_cache_elements_per_token(&self) -> usize {
        (0..self.num_layers())
            .filter_map(|idx| self.layer_kv_cache_elements_per_token(idx))
            .sum()
    }
    fn kv_cache_group_ids(&self) -> Vec<u32> {
        if self.has_kv_cache_sharing() {
            self.kv_cache_topology().group_ids()
        } else {
            vec![0]
        }
    }
    fn attention_layer_spec(&self, layer_idx: usize) -> AttentionLayerSpec {
        AttentionLayerSpec {
            q_heads: self.num_attn_heads_for_layer(layer_idx),
            kv_heads: self.num_kv_heads_for_layer(layer_idx),
            k_head_dim: self.k_head_dim_for_layer(layer_idx),
            v_head_dim: self.v_head_dim_for_layer(layer_idx),
        }
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        select_attention_backend(self)
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        select_attention_backend_for_layer(self, layer_idx)
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        select_kv_cache_layout(KvCacheLayout::Standard, self)
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        select_kv_cache_layout_for_layer(KvCacheLayout::Standard, self, layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        2 * self.num_kv_heads() * self.k_head_dim().max(self.v_head_dim())
    }

    fn prefix_prefill_attention_features(
        &self,
        _layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        None
    }
}

/// A model's windowed layers whose paged K/V lives in a pool of its own: each sequence keeps only its window's blocks
/// there (and a prompt chunk's), their ids apart from the whole-context layers'.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlidingKvGroup {
    pub window: usize,
    /// per layer (the model's own and auxiliary ones), whether it stores into the group's pool
    pub layers: Vec<bool>,
}

/// The sliding group of a model with both windowed and whole-context paged layers, its windows all one size; `None`
/// where every paged layer attends its whole context, or every one is windowed, or the windows differ. A layer
/// reading another's cache goes where its owner does; the auxiliary layers (a drafter's) attend whole contexts.
pub fn sliding_kv_group<C: ModelConfigLike + ?Sized>(config: &C) -> Option<SlidingKvGroup> {
    let num_layers = config.num_layers();
    let own_layers = num_layers - config.auxiliary_paged_layers();
    let topology = config.kv_cache_topology();
    let window_of = |layer: usize| {
        let owner = if config.has_kv_cache_sharing() {
            topology.owner_for_layer(layer)
        } else {
            layer
        };
        (owner < own_layers && config.layer_has_paged_kv_cache(owner))
            .then(|| config.layer_sliding_window(owner))
            .flatten()
    };
    let windows = (0..num_layers).map(window_of).collect::<Vec<_>>();
    let window = windows.iter().flatten().copied().next()?;
    let whole = (0..num_layers)
        .any(|layer| windows[layer].is_none() && config.layer_has_paged_kv_cache(layer));
    (whole && windows.iter().flatten().all(|&w| w == window)).then(|| SlidingKvGroup {
        window,
        layers: windows.iter().map(Option::is_some).collect(),
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixPrefillAttentionFeatures {
    pub has_alibi: bool,
    pub has_sinks: bool,
    pub has_softcap: bool,
    pub has_sliding_window: bool,
}

#[derive(Clone)]
pub struct ModelConfigMetadata {
    pub max_seq_len: usize,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_kv_heads: usize,
    pub num_attn_heads: usize,
    pub sliding_window: Option<usize>,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub kv_cache_layout: KvCacheLayout,
}

impl ModelConfigLike for ModelConfigMetadata {
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn num_attn_heads(&self) -> usize {
        self.num_attn_heads
    }
    fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }
    fn num_layers(&self) -> usize {
        self.num_layers
    }
    fn k_head_dim(&self) -> usize {
        self.k_head_dim
    }
    fn v_head_dim(&self) -> usize {
        self.v_head_dim
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        match self.kv_cache_layout {
            KvCacheLayout::Mla { .. } => AttentionBackendKind::Standard,
            KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
                select_attention_backend(self)
            }
        }
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        match self.kv_cache_layout {
            KvCacheLayout::Mla { .. } => AttentionBackendKind::Standard,
            KvCacheLayout::FlashInferHnd | KvCacheLayout::Standard => {
                select_attention_backend_for_layer(self, layer_idx)
            }
        }
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        select_kv_cache_layout(self.kv_cache_layout, self)
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        select_kv_cache_layout_for_layer(self.kv_cache_layout, self, layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        match self.kv_cache_layout() {
            KvCacheLayout::Standard | KvCacheLayout::FlashInferHnd => {
                2 * self.num_kv_heads * self.k_head_dim.max(self.v_head_dim)
            }
            KvCacheLayout::Mla {
                kv_lora_rank,
                kpe_head_dim,
            } => kv_lora_rank + kpe_head_dim,
        }
    }
}

/// A model's [`ModelConfigMetadata`] with each layer's attention window (`None` attends the whole context), so its
/// sliding layers can form a group ([`sliding_kv_group`]); layers past `layer_windows` (a draft head's) keep
/// their whole context.
#[derive(Clone)]
pub struct WindowedModelConfig {
    pub base: ModelConfigMetadata,
    /// The windowed layers' own metadata, where their heads or K/V differ from the others'.
    pub windowed: Option<ModelConfigMetadata>,
    /// The layers past `layer_windows` have the windowed ones' heads.
    pub windowed_tail: bool,
    pub layer_windows: Vec<Option<usize>>,
    /// The attention features every layer's prefix prefill runs with (the window filled in per layer), where the model
    /// declares them; without, a prompt's workspace is planned for the gather fallback.
    pub prefix_features: Option<PrefixPrefillAttentionFeatures>,
}

impl WindowedModelConfig {
    fn layer(&self, layer_idx: usize) -> &ModelConfigMetadata {
        match &self.windowed {
            Some(windowed)
                if self.layer_sliding_window(layer_idx).is_some()
                    || self.windowed_tail && layer_idx >= self.layer_windows.len() =>
            {
                windowed
            }
            _ => &self.base,
        }
    }
}

impl ModelConfigLike for WindowedModelConfig {
    fn max_seq_len(&self) -> usize {
        self.base.max_seq_len()
    }
    fn hidden_size(&self) -> usize {
        self.base.hidden_size()
    }
    fn num_attn_heads(&self) -> usize {
        self.base.num_attn_heads()
    }
    fn num_kv_heads(&self) -> usize {
        self.base.num_kv_heads()
    }
    fn num_layers(&self) -> usize {
        self.base.num_layers()
    }
    fn k_head_dim(&self) -> usize {
        self.base.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.base.v_head_dim()
    }
    fn num_attn_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.layer(layer_idx).num_attn_heads()
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.layer(layer_idx).num_kv_heads()
    }
    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.layer(layer_idx).k_head_dim()
    }
    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.layer(layer_idx).v_head_dim()
    }
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        Some(self.layer(layer_idx).kv_cache_elements_per_token())
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.base.attention_backend_kind()
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        self.layer(layer_idx)
            .attention_backend_kind_for_layer(layer_idx)
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.base.kv_cache_layout()
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        self.layer(layer_idx).kv_cache_layout_for_layer(layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.base.kv_cache_elements_per_token()
    }
    fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        self.layer_windows.get(layer_idx).copied().flatten()
    }
    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        self.prefix_features
            .map(|features| PrefixPrefillAttentionFeatures {
                has_sliding_window: self.layer_sliding_window(layer_idx).is_some(),
                ..features
            })
    }
}

/// Base config plus per-layer KV head counts (including `0` for no-op / linear-attention layers).
#[derive(Clone)]
pub struct PerLayerKvConfig {
    pub base: ModelConfigMetadata,
    pub layer_kv_heads: Vec<usize>,
}

impl ModelConfigLike for PerLayerKvConfig {
    fn max_seq_len(&self) -> usize {
        self.base.max_seq_len()
    }
    fn hidden_size(&self) -> usize {
        self.base.hidden_size()
    }
    fn num_attn_heads(&self) -> usize {
        self.base.num_attn_heads()
    }
    fn num_kv_heads(&self) -> usize {
        self.base.num_kv_heads()
    }
    fn num_layers(&self) -> usize {
        self.base.num_layers()
    }
    fn k_head_dim(&self) -> usize {
        self.base.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.base.v_head_dim()
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.layer_kv_heads
            .get(layer_idx)
            .copied()
            .unwrap_or_else(|| self.base.num_kv_heads())
    }
    fn uses_own_kv_cache_for_layer(&self, layer_idx: usize) -> bool {
        self.num_kv_heads_for_layer(layer_idx) > 0
    }
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        let kv = self.num_kv_heads_for_layer(layer_idx);
        Some(kv * (self.base.k_head_dim() + self.base.v_head_dim()))
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.base.attention_backend_kind()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.base.kv_cache_layout()
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.base.kv_cache_elements_per_token()
    }
}

/// Base config plus a per-layer mask of which layers keep a paged KV cache.
///
/// Hybrid models interleave attention layers with linear/recurrent ones that hold no paged cache.
/// Sizing the cache off `num_layers` there over-allocates by the ratio of attention to total layers.
#[derive(Clone)]
pub struct HybridPagedKvCacheConfig {
    base: ModelConfigMetadata,
    paged_layers: Vec<bool>,
    prefix_prefill_attention_features: Vec<Option<PrefixPrefillAttentionFeatures>>,
    recurrent_state_bytes: usize,
    attends_in_place: bool,
}

impl HybridPagedKvCacheConfig {
    pub fn new(base: ModelConfigMetadata, paged_layers: Vec<bool>) -> Self {
        let num_layers = base.num_layers();
        Self {
            base,
            paged_layers,
            prefix_prefill_attention_features: vec![None; num_layers],
            recurrent_state_bytes: 0,
            attends_in_place: false,
        }
    }

    pub fn with_recurrent_state_bytes(mut self, bytes: usize) -> Self {
        self.recurrent_state_bytes = bytes;
        self
    }

    /// The model attends over its paged cache with its own kernel, in place.
    pub fn with_attention_in_place(mut self) -> Self {
        self.attends_in_place = true;
        self
    }

    pub fn with_uniform_prefix_prefill_attention_features(
        mut self,
        features: PrefixPrefillAttentionFeatures,
    ) -> Self {
        for (features_slot, has_paged_cache) in self
            .prefix_prefill_attention_features
            .iter_mut()
            .zip(&self.paged_layers)
        {
            if *has_paged_cache {
                *features_slot = Some(features);
            }
        }
        self
    }
}

impl ModelConfigLike for HybridPagedKvCacheConfig {
    fn recurrent_state_bytes_per_sequence(&self) -> usize {
        self.recurrent_state_bytes
    }

    fn attends_paged_cache_in_place(&self) -> bool {
        self.attends_in_place
    }

    fn max_seq_len(&self) -> usize {
        self.base.max_seq_len()
    }
    fn num_layers(&self) -> usize {
        self.base.num_layers()
    }
    fn hidden_size(&self) -> usize {
        self.base.hidden_size()
    }
    fn num_kv_heads(&self) -> usize {
        self.base.num_kv_heads()
    }
    fn num_attn_heads(&self) -> usize {
        self.base.num_attn_heads()
    }
    fn k_head_dim(&self) -> usize {
        self.base.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.base.v_head_dim()
    }
    fn num_attn_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.base.num_attn_heads_for_layer(layer_idx)
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.base.num_kv_heads_for_layer(layer_idx)
    }
    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.base.k_head_dim_for_layer(layer_idx)
    }
    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        self.base.v_head_dim_for_layer(layer_idx)
    }
    fn has_kv_cache_sharing(&self) -> bool {
        self.base.has_kv_cache_sharing()
    }
    fn kv_cache_topology(&self) -> KvCacheTopology {
        self.base.kv_cache_topology()
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.base.attention_backend_kind()
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        self.base.attention_backend_kind_for_layer(layer_idx)
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.base.kv_cache_layout()
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        self.base.kv_cache_layout_for_layer(layer_idx)
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.base.kv_cache_elements_per_token()
    }
    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.paged_layers.get(layer_idx).copied().unwrap_or(true)
    }
    // a recurrent layer runs no attention
    fn layer_is_attended(&self, layer_idx: usize) -> bool {
        self.layer_has_paged_kv_cache(layer_idx)
    }
    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        if !self.layer_has_paged_kv_cache(layer_idx) {
            return None;
        }
        self.prefix_prefill_attention_features
            .get(layer_idx)
            .copied()
            .flatten()
    }
}

/// Geometry of the auxiliary paged layers a drafter keeps in the target's cache, declared before the cache exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxiliaryPagedLayers {
    pub count: usize,
    pub num_attn_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    // false for layers no attention kernel reads (QSA's indexer keys, which it copies out cell by cell)
    pub attended: bool,
    // fattn alone attends over these layers, reading q8 and half caches: they take the model's q8, never its f32
    pub on_fattn: bool,
    // the model's attention gathers the cells these layers select (QSA's), a few a step, rather than reading its cache
    pub gathers_kept_cells: bool,
    // above 1, each layer's rows pool by this many cells (QSA's indexer): the per-token rows move to host memory and a
    // second group of `count` layers keeps each pool's key across its cells, K the first half and V the second
    pub pooled_ratio: usize,
}

impl AuxiliaryPagedLayers {
    /// The paged layers this geometry adds: `count`, and as many pooled ones.
    pub fn layers(&self) -> usize {
        if self.pooled_ratio > 1 {
            2 * self.count
        } else {
            self.count
        }
    }

    /// The width of a pooled layer's K and V rows: a pool's key split over its cells and K and V.
    pub fn pooled_head_dim(&self) -> usize {
        self.head_dim / (2 * self.pooled_ratio.max(1))
    }

    /// K and V bytes one token takes over every auxiliary layer, at `value_bytes` per element.
    pub fn bytes_per_token(&self, value_bytes: usize) -> usize {
        self.host_bytes_per_token(value_bytes) + self.device_bytes_per_token(value_bytes)
    }

    /// Of [`Self::bytes_per_token`], the bytes a CUDA device keeps in its own memory.
    pub fn device_bytes_per_token(&self, value_bytes: usize) -> usize {
        let width = if self.pooled_ratio > 1 {
            self.pooled_head_dim()
        } else {
            self.head_dim
        };
        self.count * 2 * self.num_kv_heads * width * value_bytes
    }

    /// Of [`Self::bytes_per_token`], the bytes host memory holds for a CUDA device.
    pub fn host_bytes_per_token(&self, value_bytes: usize) -> usize {
        if self.pooled_ratio > 1 {
            self.count * 2 * self.num_kv_heads * self.head_dim * value_bytes
        } else {
            0
        }
    }
}

/// A model's cache config with auxiliary paged layers appended after its own.
pub struct AuxiliaryPagedKvCacheConfig {
    base: std::sync::Arc<dyn ModelConfigLike + Send + Sync>,
    auxiliary: AuxiliaryPagedLayers,
}

impl AuxiliaryPagedKvCacheConfig {
    pub fn new(
        base: std::sync::Arc<dyn ModelConfigLike + Send + Sync>,
        auxiliary: AuxiliaryPagedLayers,
    ) -> Self {
        Self { base, auxiliary }
    }

    fn is_auxiliary(&self, layer_idx: usize) -> bool {
        layer_idx >= self.base.num_layers()
    }

    // an auxiliary layer of the pooled group
    fn is_pooled(&self, layer_idx: usize) -> bool {
        self.auxiliary.pooled_ratio > 1
            && layer_idx >= self.base.num_layers() + self.auxiliary.count
    }

    fn auxiliary_head_dim(&self, layer_idx: usize) -> usize {
        if self.is_pooled(layer_idx) {
            self.auxiliary.pooled_head_dim()
        } else {
            self.auxiliary.head_dim
        }
    }
}

impl ModelConfigLike for AuxiliaryPagedKvCacheConfig {
    fn max_seq_len(&self) -> usize {
        self.base.max_seq_len()
    }
    // a drafter's layers attend the whole context; the model's keep their windows
    fn layer_sliding_window(&self, layer_idx: usize) -> Option<usize> {
        if self.is_auxiliary(layer_idx) {
            None
        } else {
            self.base.layer_sliding_window(layer_idx)
        }
    }
    fn attends_paged_cache_in_place(&self) -> bool {
        self.base.attends_paged_cache_in_place()
    }
    fn auxiliary_layer_on_fattn(&self, layer_idx: usize) -> bool {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary.on_fattn
        } else {
            self.base.auxiliary_layer_on_fattn(layer_idx)
        }
    }
    fn num_layers(&self) -> usize {
        self.base.num_layers() + self.auxiliary.layers()
    }
    fn hidden_size(&self) -> usize {
        self.base.hidden_size()
    }
    fn num_kv_heads(&self) -> usize {
        self.base.num_kv_heads()
    }
    fn num_attn_heads(&self) -> usize {
        self.base.num_attn_heads()
    }
    fn k_head_dim(&self) -> usize {
        self.base.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.base.v_head_dim()
    }
    fn num_attn_heads_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary.num_attn_heads
        } else {
            self.base.num_attn_heads_for_layer(layer_idx)
        }
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary.num_kv_heads
        } else {
            self.base.num_kv_heads_for_layer(layer_idx)
        }
    }
    fn k_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary_head_dim(layer_idx)
        } else {
            self.base.k_head_dim_for_layer(layer_idx)
        }
    }
    fn v_head_dim_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary_head_dim(layer_idx)
        } else {
            self.base.v_head_dim_for_layer(layer_idx)
        }
    }
    // a sharing base keeps its topology; auxiliary layers always own their cache
    fn has_kv_cache_sharing(&self) -> bool {
        self.base.has_kv_cache_sharing()
    }
    fn kv_cache_topology(&self) -> KvCacheTopology {
        let base = self.base.kv_cache_topology();
        let owners = (0..self.num_layers())
            .map(|layer| {
                if self.is_auxiliary(layer) {
                    layer
                } else {
                    base.owner_for_layer(layer)
                }
            })
            .collect();
        KvCacheTopology::from_layer_owners(owners)
    }
    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.is_auxiliary(layer_idx) || self.base.layer_has_paged_kv_cache(layer_idx)
    }
    fn auxiliary_paged_layers(&self) -> usize {
        self.base.auxiliary_paged_layers() + self.auxiliary.layers()
    }
    fn gathers_kept_cells(&self) -> bool {
        self.auxiliary.gathers_kept_cells || self.base.gathers_kept_cells()
    }
    fn layer_kv_on_host(&self, layer_idx: usize) -> bool {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary.pooled_ratio > 1 && !self.is_pooled(layer_idx)
        } else {
            self.base.layer_kv_on_host(layer_idx)
        }
    }
    fn layer_is_attended(&self, layer_idx: usize) -> bool {
        if self.is_auxiliary(layer_idx) {
            self.auxiliary.attended
        } else {
            self.base.layer_is_attended(layer_idx)
        }
    }
    fn recurrent_state_bytes_per_sequence(&self) -> usize {
        self.base.recurrent_state_bytes_per_sequence()
    }
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        if self.is_auxiliary(layer_idx) {
            Some(2 * self.auxiliary.num_kv_heads * self.auxiliary_head_dim(layer_idx))
        } else {
            self.base.layer_kv_cache_elements_per_token(layer_idx)
        }
    }
    fn attention_backend_kind(&self) -> AttentionBackendKind {
        self.base.attention_backend_kind()
    }
    fn attention_backend_kind_for_layer(&self, layer_idx: usize) -> AttentionBackendKind {
        if self.is_auxiliary(layer_idx) {
            select_attention_backend_for_layer(self, layer_idx)
        } else {
            self.base.attention_backend_kind_for_layer(layer_idx)
        }
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.base.kv_cache_layout()
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> KvCacheLayout {
        if self.is_auxiliary(layer_idx) {
            select_kv_cache_layout_for_layer(KvCacheLayout::Standard, self, layer_idx)
        } else {
            self.base.kv_cache_layout_for_layer(layer_idx)
        }
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.base.kv_cache_elements_per_token()
    }
    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<PrefixPrefillAttentionFeatures> {
        if self.is_auxiliary(layer_idx) {
            None
        } else {
            self.base.prefix_prefill_attention_features(layer_idx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AttentionBackendKind, AuxiliaryPagedKvCacheConfig, AuxiliaryPagedLayers, KvCacheLayout,
        KvCacheTopology, ModelConfigLike, ModelConfigMetadata, WindowedModelConfig,
        sliding_kv_group,
    };

    // a stack's mixed windows form a group, a draft head's layer past them attending whole; a stack that never slides,
    // or slides everywhere (no whole-context layer to keep the rest), forms none
    #[test]
    fn windowed_configs_group_their_sliding_layers() {
        const WINDOW: usize = 4;
        let windowed = |windows: Vec<Option<usize>>, layers: usize| WindowedModelConfig {
            windowed: None,
            windowed_tail: false,
            base: ModelConfigMetadata {
                max_seq_len: 64,
                num_layers: layers,
                hidden_size: 8,
                num_kv_heads: 1,
                num_attn_heads: 1,
                sliding_window: windows.iter().flatten().next().copied(),
                k_head_dim: 8,
                v_head_dim: 8,
                kv_cache_layout: KvCacheLayout::Standard,
            },
            layer_windows: windows,
            prefix_features: None,
        };
        let group = sliding_kv_group(&windowed(vec![Some(WINDOW), None, Some(WINDOW)], 4)).unwrap();
        assert_eq!(group.window, WINDOW);
        assert_eq!(group.layers, vec![true, false, true, false]);
        assert!(sliding_kv_group(&windowed(vec![None; 3], 3)).is_none());
        assert!(sliding_kv_group(&windowed(vec![Some(WINDOW); 3], 3)).is_none());
    }

    #[test]
    fn all_own_topology_uses_single_prefix_cache_group() {
        let topology = KvCacheTopology::all_own(4);
        assert_eq!(topology.group_ids(), vec![0]);
        assert!(!topology.has_shared_layers());
        assert!(topology.uses_own_kv_cache_for_layer(3));
    }

    #[test]
    fn shared_topology_groups_by_owner_layers() {
        let topology = KvCacheTopology::from_layer_owners(vec![0, 1, 0, 1, 4]);
        assert_eq!(topology.group_ids(), vec![0, 1, 4]);
        assert!(topology.has_shared_layers());
        assert!(topology.uses_own_kv_cache_for_layer(1));
        assert!(!topology.uses_own_kv_cache_for_layer(2));
        assert_eq!(topology.owner_for_layer(3), 1);
    }

    #[test]
    fn auxiliary_layers_follow_the_model_with_their_own_geometry() {
        let base = ModelConfigMetadata {
            max_seq_len: 32_768,
            num_layers: 4,
            hidden_size: 896,
            num_kv_heads: 2,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let base_total = base.total_kv_cache_elements_per_token();
        let hybrid = super::HybridPagedKvCacheConfig::new(base, vec![true, false, false, true]);
        let config = AuxiliaryPagedKvCacheConfig::new(
            std::sync::Arc::new(hybrid),
            AuxiliaryPagedLayers {
                count: 2,
                num_attn_heads: 8,
                num_kv_heads: 4,
                head_dim: 64,
                attended: true,
                on_fattn: false,
                gathers_kept_cells: false,
                pooled_ratio: 0,
            },
        );
        assert_eq!(config.num_layers(), 6);
        assert_eq!(config.auxiliary_paged_layers(), 2);
        assert!(!config.layer_has_paged_kv_cache(1));
        assert!(config.layer_has_paged_kv_cache(5));
        assert_eq!(config.num_kv_heads_for_layer(4), 4);
        assert_eq!(config.k_head_dim_for_layer(5), 64);
        assert_eq!(config.num_kv_heads_for_layer(0), 2);
        assert_eq!(
            config.layer_kv_cache_elements_per_token(4),
            Some(2 * 4 * 64)
        );
        assert_eq!(
            config.total_kv_cache_elements_per_token(),
            base_total / 2 + 2 * (2 * 4 * 64)
        );
        assert!(config.prefix_prefill_attention_features(4).is_none());
    }

    #[test]
    fn hybrid_totals_skip_layers_without_a_paged_cache() {
        let base = ModelConfigMetadata {
            max_seq_len: 32_768,
            num_layers: 4,
            hidden_size: 896,
            num_kv_heads: 2,
            num_attn_heads: 16,
            sliding_window: None,
            k_head_dim: 128,
            v_head_dim: 128,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let per_layer = base.kv_cache_elements_per_token();
        assert_eq!(base.total_kv_cache_elements_per_token(), 4 * per_layer);

        let hybrid = super::HybridPagedKvCacheConfig::new(base, vec![true, false, false, true]);
        assert_eq!(hybrid.total_kv_cache_elements_per_token(), 2 * per_layer);
        assert_eq!(hybrid.layer_kv_cache_elements_per_token(1), None);
    }

    #[test]
    fn every_cuda_layer_takes_the_hnd_layout() {
        let config = |num_attn_heads, num_kv_heads, k_head_dim| ModelConfigMetadata {
            max_seq_len: 32_768,
            num_layers: 24,
            hidden_size: 1152,
            num_kv_heads,
            num_attn_heads,
            sliding_window: None,
            k_head_dim,
            v_head_dim: k_head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        };
        let cuda = cfg!(all(feature = "cuda", target_family = "unix"));
        let (kind, layout) = if cuda {
            (
                AttentionBackendKind::FlashInfer,
                KvCacheLayout::FlashInferHnd,
            )
        } else {
            (AttentionBackendKind::Standard, KvCacheLayout::Standard)
        };
        // fattn decodes the first three; a head dim it lacks (72) and 512 without GQA gather over the same layout
        for (q_heads, kv_heads, head_dim) in [
            (18, 2, 64),
            (18, 2, 80),
            (18, 2, 512),
            (2, 2, 512),
            (18, 2, 72),
        ] {
            let config = config(q_heads, kv_heads, head_dim);
            assert_eq!(config.attention_backend_kind(), kind);
            assert_eq!(config.kv_cache_layout(), layout);
        }
    }
}
