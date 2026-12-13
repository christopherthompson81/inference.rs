mod default_scheduler;
mod paged_scheduler;

use std::sync::Arc;

pub use default_scheduler::{DefaultScheduler, DefaultSchedulerMethod, DefaultSchedulerOutput};
pub use paged_scheduler::{
    PagedAttentionScheduler, PagedAttentionSchedulerConfig, PagedAttentionSchedulerOutput,
};
use tokio::sync::Mutex;

use crate::{
    engine::IntervalLogger,
    paged_attention::{
        CacheConfig, KVCacheManager,
        block_hash::{BlockHash, MultimodalKind},
    },
    sequence::Sequence,
    speculative::SpeculativePrefixCheckpointPolicy,
};

pub(crate) const IMAGE_MODALITY: u8 = 1 << 0;
pub(crate) const AUDIO_MODALITY: u8 = 1 << 1;
pub(crate) const VIDEO_MODALITY: u8 = 1 << 2;
pub const DEFAULT_MAX_NUM_BATCHED_TOKENS: usize = 4096;
pub const DEFAULT_MAX_PREFILL_CHUNK_TOKENS: usize =
    crate::paged_attention::DEFAULT_PROMPT_CHUNK_TOKENS;
pub const DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL: usize = 8;
// a lone prompt's chunk with nothing decoding beside it: prefill throughput levels off from here (Inkling 2 on a 3090:
// 1,543 tok/s at 512, 1,864 at 2048, 1,929 at 4096), and a longer one leaves too little room on a card the cache fills
pub(crate) const LONE_PROMPT_CHUNK_TOKENS: usize = 2048;
// an iGPU's prompt chunk: its working set comes out of host RAM, and past 1024 tokens it grows faster than the chunk
// (Lightning: +4.3 GB at 1024, +21 GB at 4096) for no speed
const IGPU_MAX_NUM_BATCHED_TOKENS: usize = 1024;

pub(crate) fn modality_signature(sequence: &Sequence) -> u8 {
    let mut signature = 0;
    if sequence.has_images()
        || sequence
            .mm_features()
            .iter()
            .any(|feature| feature.kind == MultimodalKind::Image)
    {
        signature |= IMAGE_MODALITY;
    }
    if sequence.has_audios()
        || sequence
            .mm_features()
            .iter()
            .any(|feature| feature.kind == MultimodalKind::Audio)
    {
        signature |= AUDIO_MODALITY;
    }
    if sequence.has_videos()
        || sequence
            .mm_features()
            .iter()
            .any(|feature| feature.kind == MultimodalKind::Video)
    {
        signature |= VIDEO_MODALITY;
    }
    signature
}

#[derive(Clone)]
pub enum SchedulerConfig {
    DefaultScheduler {
        method: DefaultSchedulerMethod,
    },
    PagedAttentionMeta {
        max_num_seqs: usize,
        max_num_batched_tokens: usize,
        max_prefill_chunk_tokens: usize,
        max_decode_steps_before_prefill: usize,
        decode_latency_target: Option<std::time::Duration>,
        prefill_chunk_pinned: bool,
        config: CacheConfig,
    },
}

/// How the paged-attention scheduler interleaves prefill and decode.
#[derive(Clone, Copy, Debug)]
pub struct SchedulerLimits {
    /// `None`: the default, or the prompt chunk when that is longer.
    pub max_num_batched_tokens: Option<usize>,
    /// `None`: the chunk the load planned (an offloaded MoE model's), else the default.
    pub max_prefill_chunk_tokens: Option<usize>,
    pub max_decode_steps_before_prefill: usize,
    /// The longest a running decode should wait between its tokens while prompts prefill: each prompt step beside
    /// decodes is sized to it from the measured prefill rate, and decides the interleave. `None`: the fixed chunk and
    /// decode steps.
    pub decode_latency_target: Option<std::time::Duration>,
}

impl Default for SchedulerLimits {
    fn default() -> Self {
        Self {
            max_num_batched_tokens: None,
            max_prefill_chunk_tokens: None,
            max_decode_steps_before_prefill: DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL,
            decode_latency_target: None,
        }
    }
}

impl SchedulerLimits {
    // (batched tokens, prompt chunk) with `planned` standing in for an unset chunk
    fn resolve(self, planned: Option<usize>, default_batched: usize) -> (usize, usize) {
        let chunk = self
            .max_prefill_chunk_tokens
            .or(planned)
            .unwrap_or(DEFAULT_MAX_PREFILL_CHUNK_TOKENS);
        let batched = self
            .max_num_batched_tokens
            .unwrap_or(default_batched.max(chunk));
        (batched, chunk)
    }
}

impl SchedulerConfig {
    /// Paged scheduling when it was requested and the loaded pipeline realized a KV cache, else fixed-size batches.
    pub async fn for_pipeline<P: crate::Pipeline + ?Sized>(
        pipeline: &Mutex<P>,
        paged_attn_requested: bool,
        max_num_seqs: usize,
        limits: SchedulerLimits,
    ) -> anyhow::Result<Self> {
        let (metadata, device) = {
            let pipeline = pipeline.lock().await;
            (pipeline.get_metadata(), pipeline.device())
        };
        if paged_attn_requested && let Some(config) = metadata.cache_config.clone() {
            let default_batched = if device.is_vulkan() && !crate::has_dedicated_memory(&device) {
                IGPU_MAX_NUM_BATCHED_TOKENS
            } else {
                DEFAULT_MAX_NUM_BATCHED_TOKENS
            };
            let (max_num_batched_tokens, max_prefill_chunk_tokens) =
                limits.resolve(metadata.prompt_chunk_tokens, default_batched);
            return Ok(Self::PagedAttentionMeta {
                max_num_seqs,
                max_num_batched_tokens,
                max_prefill_chunk_tokens,
                max_decode_steps_before_prefill: limits.max_decode_steps_before_prefill,
                decode_latency_target: limits.decode_latency_target,
                prefill_chunk_pinned: limits.max_prefill_chunk_tokens.is_some(),
                config,
            });
        }
        Self::fixed(max_num_seqs)
    }

    /// Batches of at most `max_num_seqs` sequences, without paged attention.
    pub fn fixed(max_num_seqs: usize) -> anyhow::Result<Self> {
        Ok(Self::DefaultScheduler {
            method: DefaultSchedulerMethod::Fixed(max_num_seqs.try_into()?),
        })
    }

    pub(crate) fn refresh_paged_cache_config(
        &mut self,
        realized_cache_config: Option<CacheConfig>,
    ) -> anyhow::Result<()> {
        match (self, realized_cache_config) {
            (Self::PagedAttentionMeta { config, .. }, Some(realized_cache_config)) => {
                *config = realized_cache_config;
                Ok(())
            }
            (Self::DefaultScheduler { .. }, None) => Ok(()),
            _ => anyhow::bail!(
                "reloaded pipeline PagedAttention mode does not match its scheduler configuration"
            ),
        }
    }

    pub fn into_scheduler(self) -> Arc<Mutex<dyn Scheduler>> {
        match self {
            Self::DefaultScheduler { method } => {
                Arc::new(Mutex::new(DefaultScheduler::new(method)))
            }
            Self::PagedAttentionMeta {
                max_num_seqs,
                max_num_batched_tokens,
                max_prefill_chunk_tokens,
                max_decode_steps_before_prefill,
                decode_latency_target,
                prefill_chunk_pinned,
                config,
            } => Arc::new(Mutex::new(PagedAttentionScheduler::new(
                PagedAttentionSchedulerConfig {
                    max_num_seqs,
                    max_num_batched_tokens,
                    max_prefill_chunk_tokens,
                    max_decode_steps_before_prefill,
                    decode_latency_target,
                    prefill_chunk_pinned,
                },
                config,
            ))),
        }
    }
}

pub enum SchedulerOutput<'a> {
    DefaultScheduler {
        output: DefaultSchedulerOutput<'a>,
    },
    PagedAttention {
        output: PagedAttentionSchedulerOutput,
        preempted_sequence_ids: Vec<usize>,
    },
}

type PrefixAdmissionCommit =
    Box<dyn FnOnce(&mut Sequence) -> inference_tensor::Result<()> + Send + 'static>;

#[must_use = "prefix validation must be committed after KV admission"]
pub struct PagedPrefixCacheValidation {
    valid_tokens: usize,
    commit: Option<PrefixAdmissionCommit>,
    reason: &'static str,
    // why the entry a shorter result fell short of went, when the prefix cache remembers
    cause: Option<&'static str>,
}

impl PagedPrefixCacheValidation {
    pub fn ready(valid_tokens: usize) -> Self {
        Self {
            valid_tokens,
            commit: None,
            reason: "ready",
            cause: None,
        }
    }

    pub fn staged<F>(valid_tokens: usize, commit: F) -> Self
    where
        F: FnOnce(&mut Sequence) -> inference_tensor::Result<()> + Send + 'static,
    {
        Self {
            valid_tokens,
            commit: Some(Box::new(commit)),
            reason: "validated",
            cause: None,
        }
    }

    pub fn with_reason(mut self, reason: &'static str) -> Self {
        self.reason = reason;
        self
    }

    pub fn with_cause(mut self, cause: Option<&'static str>) -> Self {
        self.cause = cause;
        self
    }

    pub fn reason(&self) -> &'static str {
        self.reason
    }

    pub fn cause(&self) -> Option<&'static str> {
        self.cause
    }

    pub fn valid_tokens(&self) -> usize {
        self.valid_tokens
    }

    pub fn commit(mut self, seq: &mut Sequence) -> inference_tensor::Result<()> {
        if let Some(commit) = self.commit.take() {
            commit(seq)?;
        }
        Ok(())
    }
}

pub trait PagedPrefixCacheValidator {
    fn validate_prefix_cache_hit(
        &mut self,
        seq: &Sequence,
        block_hashes: &[BlockHash],
        cached_tokens: usize,
        block_size: usize,
    ) -> inference_tensor::Result<PagedPrefixCacheValidation>;

    fn release_recurrent_state(
        &mut self,
        _sequence_id: usize,
        _slot_idx: usize,
    ) -> inference_tensor::Result<bool> {
        Ok(false)
    }
}

pub trait Scheduler: Send + Sync {
    fn schedule(
        &mut self,
        logger: &IntervalLogger,
        prefix_validator: Option<&mut dyn PagedPrefixCacheValidator>,
    ) -> SchedulerOutput<'_>;
    fn waiting_len(&self) -> usize;
    fn running_len(&self) -> usize;
    fn add_seq(&mut self, seq: Sequence);
    fn cancel_closed_response_groups(&mut self);
    /// This may do nothing. It depends on the implementation
    fn free_finished_sequence_groups(&mut self);
    /// Get recurrent state pool indices of finished sequences for freeing.
    /// Called before free_finished_sequence_groups to allow cleanup of hybrid cache slots.
    fn get_finished_recurrent_slots(&self) -> Vec<(usize, usize)>;
    /// Get IDs of finished sequences before free_finished_sequence_groups removes them.
    fn get_finished_sequence_ids(&self) -> Vec<usize>;
    /// Finished text replies worth prefilling for the next turn (prompt and generated tokens, and the prompt's length),
    /// only while no other request waits.
    fn finished_reply_prefixes(&self) -> Vec<(Vec<u32>, usize)> {
        Vec::new()
    }

    // PagedAttention metadata
    fn block_size(&self) -> Option<usize>;
    fn kv_cache_manager(&self) -> Option<Arc<Mutex<KVCacheManager>>>;

    /// Set whether prefix caching is enabled. Called by Engine after creation
    /// to synchronize with the global no_prefix_cache setting.
    fn set_prefix_caching_enabled(&mut self, enabled: bool);

    fn set_requires_uniform_prompt_batch(&mut self, _required: bool) {}

    fn set_requires_uniform_completion_batch(&mut self, _required: bool) {}

    fn set_requires_uniform_media_batch(&mut self, _required: bool) {}

    fn set_supports_packed_prefill(&mut self, _supported: bool) {}

    fn set_prefill_has_per_sequence_state(&mut self, _enabled: bool) {}

    fn set_scheduler_visible_prompt_chunks(
        &mut self,
        _enabled: bool,
        _require_block_alignment: bool,
        _prefix_policy: SpeculativePrefixCheckpointPolicy,
    ) {
    }

    /// Whether each prompt step's activations are checked against free memory (the model reports their size), so a
    /// prompt with nothing decoding beside it may take the whole token budget in one chunk.
    fn set_prompt_activations_admitted(&mut self, _admitted: bool) {}

    /// Whether a prompt step also carries the running decodes, as one-token final chunks.
    fn set_mixed_paged_steps(&mut self, _enabled: bool) {}

    fn defer_prompt_tail(&mut self, _first_omitted_sequence_id: usize) {}

    fn set_waiting_prompt_preemption_enabled(&mut self, _enabled: bool) {}

    fn can_continue_decode_batch(&self, _sequence_ids: &[usize]) -> bool {
        false
    }

    fn record_decode_continuation(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PagedCacheType;
    use std::num::NonZeroUsize;

    fn cache_config(num_gpu_blocks: usize) -> CacheConfig {
        CacheConfig {
            block_size: 32,
            num_gpu_blocks,
            cache_type: PagedCacheType::Auto,
            layer_types: Vec::new(),
            kv_cache_group_ids: vec![0, 1],
            sliding: None,
        }
    }

    #[test]
    fn a_planned_prompt_chunk_stands_in_for_an_unset_one() {
        let unset = SchedulerLimits::default();
        let batched = DEFAULT_MAX_NUM_BATCHED_TOKENS;
        assert_eq!(
            unset.resolve(None, batched),
            (batched, DEFAULT_MAX_PREFILL_CHUNK_TOKENS)
        );
        assert_eq!(unset.resolve(Some(8192), batched), (8192, 8192));
        let set = SchedulerLimits {
            max_num_batched_tokens: Some(2048),
            max_prefill_chunk_tokens: Some(1024),
            ..unset
        };
        assert_eq!(set.resolve(Some(8192), batched), (2048, 1024));
        // an iGPU's smaller default, never below the chunk the load planned
        assert_eq!(
            unset.resolve(None, IGPU_MAX_NUM_BATCHED_TOKENS),
            (
                IGPU_MAX_NUM_BATCHED_TOKENS,
                DEFAULT_MAX_PREFILL_CHUNK_TOKENS
            )
        );
        assert_eq!(
            unset.resolve(Some(2048), IGPU_MAX_NUM_BATCHED_TOKENS),
            (2048, 2048)
        );
    }

    #[test]
    fn refresh_paged_cache_config_preserves_scheduler_limits() -> anyhow::Result<()> {
        let mut scheduler = SchedulerConfig::PagedAttentionMeta {
            max_num_seqs: 16,
            max_num_batched_tokens: 4096,
            max_prefill_chunk_tokens: 512,
            max_decode_steps_before_prefill: 8,
            decode_latency_target: None,
            prefill_chunk_pinned: false,
            config: cache_config(128),
        };

        scheduler.refresh_paged_cache_config(Some(cache_config(256)))?;

        let SchedulerConfig::PagedAttentionMeta {
            max_num_seqs,
            max_num_batched_tokens,
            max_prefill_chunk_tokens,
            max_decode_steps_before_prefill,
            config,
            ..
        } = scheduler
        else {
            panic!("expected PagedAttention scheduler")
        };
        assert_eq!(max_num_seqs, 16);
        assert_eq!(max_num_batched_tokens, 4096);
        assert_eq!(max_prefill_chunk_tokens, 512);
        assert_eq!(max_decode_steps_before_prefill, 8);
        assert_eq!(config.num_gpu_blocks, 256);
        assert_eq!(config.kv_cache_group_ids, vec![0, 1]);
        Ok(())
    }

    #[test]
    fn refresh_paged_cache_config_rejects_mode_mismatch() {
        let mut scheduler = SchedulerConfig::DefaultScheduler {
            method: DefaultSchedulerMethod::Fixed(NonZeroUsize::new(1).unwrap()),
        };
        assert!(
            scheduler
                .refresh_paged_cache_config(Some(cache_config(128)))
                .is_err()
        );

        let mut scheduler = SchedulerConfig::PagedAttentionMeta {
            max_num_seqs: 16,
            max_num_batched_tokens: 4096,
            max_prefill_chunk_tokens: 512,
            max_decode_steps_before_prefill: 8,
            decode_latency_target: None,
            prefill_chunk_pinned: false,
            config: cache_config(128),
        };
        assert!(scheduler.refresh_paged_cache_config(None).is_err());
    }
}
