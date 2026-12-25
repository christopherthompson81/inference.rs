//! The Scheduler uses a KVCacheManager to schedule and automatically batch sequences.
//! The primary method `schedule` returns the batched sequences as inputs.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex, atomic::Ordering},
};

use tracing::{info, warn};

use crate::{
    Response, TERMINATE_ALL_NEXT_STEP,
    engine::IntervalLogger,
    get_mut_arcmutex,
    paged_attention::{
        block_hash::{
            BlockHash, MultiModalFeature, clamp_prefix_cache_hit_len, compute_block_hashes,
            compute_new_block_hashes,
        },
        kv_cache_manager::KVCacheManager,
    },
    pipeline::prompt_chunks::{PromptChunkPlan, build_prompt_chunk_plan, next_prompt_chunk_group},
    scheduler::{
        LONE_PROMPT_CHUNK_TOKENS, PagedPrefixCacheValidation, PagedPrefixCacheValidator, Scheduler,
        SchedulerOutput, modality_signature,
    },
    sequence::{
        SeqStepType, Sequence, SequenceState, StopReason, clamp_prefix_cache_len_for_mm_features,
    },
    speculative::{SpeculativePrefixCheckpointPolicy, target::clamp_speculative_prefix_cache_hit},
};

use crate::paged_attention::CacheConfig;

/// Bucket key: (sequence length bucket, cached prefix, raw request, media, token offset)
type BucketKey = (usize, usize, Option<usize>, u8, usize);

const RAGGED_PROMPT_BUCKET_TOKENS: usize = 256;
/// Decode rows a prompt step carried.
pub const MIXED_DECODE_ROWS_METRIC: &str = "inference_paged_mixed_decode_rows_total";
/// Prompt steps that carried no decode row and running sequences a prompt step left out, by `reason`.
pub const MIXED_DECODE_SKIPS_METRIC: &str = "inference_paged_mixed_decode_skips_total";
// the shortest chunk memory pressure halves a lone prompt's down to; below it the step runs as planned
#[cfg(any(test, feature = "cuda"))]
const MIN_SHRUNK_PROMPT_CHUNK_TOKENS: usize = 256;
// the shortest prompt step a latency target sizes: below it a step is mostly fixed cost
const MIN_LATENCY_CHUNK_TOKENS: usize = 256;
// how a latency target's chunk moves on a measured gap: down past the target, up well under it
const LATENCY_CHUNK_SHRINK: (usize, usize) = (3, 4);
const LATENCY_CHUNK_GROW: (usize, usize) = (23, 20);
const LATENCY_CHUNK_GROW_BELOW: (u32, u32) = (7, 10);
#[derive(Clone, Copy)]
enum BatchKind {
    Prompt,
    Completion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockHashUpdate {
    Append,
    Rebuild,
}

struct PromptBatch {
    scheduled: VecDeque<Arc<Mutex<Sequence>>>,
    chunk_size: Option<usize>,
    chunks: Option<Vec<PromptChunkPlan>>,
}

/// Allow sequences to wait for 64 scheduling passes before warning of deprivation.
const WAITING_TIMEOUT: usize = 64;
// a prompt's blocks past its match that were never cached: the new tail of a turn, not a miss
const NOT_CACHED: &str = "not_cached";
const EVICTED: &str = "evicted";
// cached tokens a lookup must lose before it is logged above debug: a hit replays a block, a shared preamble restores
// nothing
const LOST_TOKENS_TO_REPORT: usize = 1024;

/// One admitted prompt's prefix lookup: its cacheable tokens, those the KV blocks matched and those reused.
struct PrefixLookup {
    seq_id: usize,
    prompt_tokens: usize,
    matched: usize,
    reused: usize,
    block_size: usize,
    // why the block after the matched run left the cache, when the pool remembers
    next_block_cause: Option<&'static str>,
    // the recurrent validation's reason and the cause of the entry it lacked
    validation: Option<(&'static str, Option<&'static str>)>,
}

// Why a prompt reused less than its cacheable blocks: the recurrent validation cut the match, or the KV blocks stopped
// (evicted, with the cause the pool recorded, or never cached)
fn prefix_miss_reason(lookup: &PrefixLookup) -> Option<(&'static str, Option<&'static str>)> {
    let cacheable = lookup.prompt_tokens.saturating_sub(1) / lookup.block_size * lookup.block_size;
    if lookup.reused >= cacheable {
        return None;
    }
    if lookup.reused < lookup.matched
        && let Some(validation) = lookup.validation
    {
        return Some(validation);
    }
    Some(match lookup.next_block_cause {
        Some(cause) => (EVICTED, Some(cause)),
        None => (NOT_CACHED, None),
    })
}

fn report_prefix_lookup(lookup: PrefixLookup) {
    let Some((reason, cause)) = prefix_miss_reason(&lookup) else {
        return;
    };
    let cause_label = cause.unwrap_or("unknown");
    let PrefixLookup {
        seq_id,
        prompt_tokens,
        matched,
        reused,
        ..
    } = lookup;
    let lost = matched.saturating_sub(reused);
    // a hit reuses one block less than it matched (the drafter's replay): only real losses count as misses
    let minor = reason != NOT_CACHED && reason != EVICTED && lost < LOST_TOKENS_TO_REPORT;
    if !minor {
        metrics::counter!("inference_prefix_cache_misses_total", "reason" => reason, "cause" => cause_label)
            .increment(1);
    }
    if reason == NOT_CACHED || minor {
        tracing::debug!(
            seq_id,
            prompt_tokens,
            matched,
            reused,
            reason,
            cause = cause_label,
            "Prefix cache lookup"
        );
    } else {
        info!(
            seq_id,
            prompt_tokens,
            matched,
            reused,
            reason,
            cause = cause_label,
            "Prefix cache reused less than the cached prefix"
        );
    }
}

pub struct PagedAttentionSchedulerOutput {
    /// Either ALL prompt or ALL completion.
    pub scheduled: Vec<Arc<Mutex<Sequence>>>,
    /// Number of cached tokens per sequence (from prefix cache hits).
    /// Only populated for prompt scheduling when prefix caching is enabled.
    pub num_cached_tokens: Vec<usize>,
    /// Per-sequence prompt chunk size selected from the batch-wide token budget.
    pub prompt_chunk_size: Option<usize>,
    /// Exact prompt ranges selected for this scheduler turn, aligned with `scheduled`.
    pub(crate) scheduled_prompt_chunks: Option<Vec<PromptChunkPlan>>,
}

impl PagedAttentionSchedulerOutput {
    /// The block-aligned end halving a lone causal prompt chunk would leave it, while that keeps at least
    /// `MIN_SHRUNK_PROMPT_CHUNK_TOKENS`.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn halved_prompt_chunk_end(&self, block_size: usize) -> Option<usize> {
        let [chunk] = self.scheduled_prompt_chunks.as_deref()? else {
            return None;
        };
        if chunk.attention_policy
            != crate::paged_attention::block_hash::MultimodalAttentionPolicy::Causal
        {
            return None;
        }
        let block_size = block_size.max(1);
        let end = (chunk.start + (chunk.end - chunk.start) / 2) / block_size * block_size;
        (end >= chunk.start + MIN_SHRUNK_PROMPT_CHUNK_TOKENS).then_some(end)
    }

    /// Halves a lone prompt chunk as `halved_prompt_chunk_end` says; false when it cannot shrink.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn halve_prompt_chunk(&mut self, block_size: usize) -> bool {
        let Some(end) = self.halved_prompt_chunk_end(block_size) else {
            return false;
        };
        if let Some(chunk) = self
            .scheduled_prompt_chunks
            .as_mut()
            .and_then(|c| c.first_mut())
        {
            chunk.end = end;
        }
        true
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn retain_prompt_prefix(&mut self, retained: usize) -> Option<usize> {
        assert!(retained > 0);
        assert_eq!(self.num_cached_tokens.len(), self.scheduled.len());
        if let Some(chunks) = self.scheduled_prompt_chunks.as_ref() {
            assert_eq!(chunks.len(), self.scheduled.len());
        }
        let first_omitted = self
            .scheduled
            .get(retained)
            .map(|seq| *get_mut_arcmutex!(seq).id())?;
        self.scheduled.truncate(retained);
        self.num_cached_tokens.truncate(retained);
        if let Some(chunks) = self.scheduled_prompt_chunks.as_mut() {
            chunks.truncate(retained);
        }
        Some(first_omitted)
    }
}

struct WideSlidingChunk {
    tokens: usize,
    blocks: usize,
    limit: usize,
    window: usize,
}

struct PromptAllocation<'a> {
    seq_id: usize,
    num_tokens: usize,
    computed_blocks: &'a [usize],
    sliding_blocks: usize,
    lazy: bool,
}

/// A latency target's prompt chunk after a decode waited `gap`: smaller past the target, larger well under it,
/// block-aligned between `MIN_LATENCY_CHUNK_TOKENS` and the step budget.
fn next_latency_chunk(
    chunk: usize,
    gap: std::time::Duration,
    target: std::time::Duration,
    block_size: usize,
    budget: usize,
) -> usize {
    let (num, den) = if gap > target {
        LATENCY_CHUNK_SHRINK
    } else if gap * LATENCY_CHUNK_GROW_BELOW.1 < target * LATENCY_CHUNK_GROW_BELOW.0 {
        LATENCY_CHUNK_GROW
    } else {
        return chunk;
    };
    let block = block_size.max(1);
    (chunk * num / den / block * block).clamp(
        MIN_LATENCY_CHUNK_TOKENS,
        budget.max(MIN_LATENCY_CHUNK_TOKENS),
    )
}

pub struct PagedAttentionSchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub max_prefill_chunk_tokens: usize,
    pub max_decode_steps_before_prefill: usize,
    /// See `SchedulerLimits::decode_latency_target`.
    pub decode_latency_target: Option<std::time::Duration>,
    /// `max_prefill_chunk_tokens` was set, so the latency target does not size the chunk.
    pub prefill_chunk_pinned: bool,
}

pub struct PagedAttentionScheduler {
    waiting: VecDeque<Arc<Mutex<Sequence>>>,
    running: VecDeque<Arc<Mutex<Sequence>>>,
    config: PagedAttentionSchedulerConfig,
    pub kv_cache_manager: Arc<tokio::sync::Mutex<KVCacheManager>>,
    block_size: usize,
    prefix_caching_enabled: bool,
    requires_uniform_prompt_batch: bool,
    requires_uniform_completion_batch: bool,
    requires_uniform_media_batch: bool,
    supports_packed_prefill: bool,
    prefill_has_per_sequence_state: bool,
    scheduler_visible_prompt_chunks: bool,
    // a sliding group's pool keeps each sequence's window plus one prompt chunk of this many tokens, so no forward may
    // take more of a sequence's prompt than that
    sliding_prompt_chunk: Option<usize>,
    prompt_chunks_require_block_alignment: bool,
    prompt_activations_admitted: bool,
    mixed_paged_steps: bool,
    // a latency target's prompt chunk beside decodes, and the gap measurements that move it
    latency_chunk: usize,
    latency_checked: Option<std::time::Instant>,
    prefix_policy: SpeculativePrefixCheckpointPolicy,
    decode_steps_since_prefill: usize,
    prompt_admission_epoch: bool,
    waiting_prompt_preemption_enabled: bool,
    next_prompt_sequence_id: Option<usize>,
    completion_cursor: usize,
    /// Block hashes per sequence for prefix caching.
    /// Computed incrementally as sequences grow.
    seq_block_hashes: HashMap<usize, Vec<BlockHash>>,
    seq_block_hash_revisions: HashMap<usize, u64>,
    /// Per-sequence waitlist counter for starvation detection.
    waiting_counts: HashMap<usize, usize>,
    finished_recurrent_slots: Vec<(usize, usize)>,
    preempted_sequence_ids: Vec<usize>,
}

impl PagedAttentionScheduler {
    /// A prompt step's tokens beside running decodes: under a latency target, the chunk the measured gaps have
    /// settled on, else `max_prefill_chunk_tokens`.
    fn latency_chunk_tokens(&self) -> usize {
        match (
            self.config.decode_latency_target,
            self.config.prefill_chunk_pinned,
        ) {
            (Some(_), false) => self.latency_chunk,
            _ => self.config.max_prefill_chunk_tokens,
        }
    }

    /// Under a latency target, the longest wait a decode's token saw since the last look, while prompts were in
    /// flight, moves the chunk: down past the target, up well under it.
    fn adapt_latency_chunk(&mut self) {
        let Some(target) = self.config.decode_latency_target else {
            return;
        };
        let since = self.latency_checked.replace(std::time::Instant::now());
        let prompts = !self.waiting.is_empty()
            || self
                .running
                .iter()
                .any(|seq| get_mut_arcmutex!(seq).is_prompt());
        if !prompts {
            return;
        }
        let Some(gap) = self
            .running
            .iter()
            .filter_map(|seq| get_mut_arcmutex!(seq).token_gap())
            .filter(|(at, _)| since.is_none_or(|since| *at > since))
            .map(|(_, gap)| gap)
            .max()
        else {
            return;
        };
        self.latency_chunk = next_latency_chunk(
            self.latency_chunk,
            gap,
            target,
            self.block_size,
            self.config.max_num_batched_tokens,
        );
    }

    pub fn new(config: PagedAttentionSchedulerConfig, cache_config: CacheConfig) -> Self {
        let latency_chunk = config.max_prefill_chunk_tokens;
        assert!(config.max_num_seqs > 0);
        assert!(config.max_num_batched_tokens > 0);
        assert!(config.max_prefill_chunk_tokens > 0);
        assert!(config.max_decode_steps_before_prefill > 0);
        info!(
            max_num_seqs = config.max_num_seqs,
            max_num_batched_tokens = config.max_num_batched_tokens,
            max_prefill_chunk_tokens = config.max_prefill_chunk_tokens,
            max_decode_steps_before_prefill = config.max_decode_steps_before_prefill,
            "Configured PagedAttention scheduler"
        );
        let sliding_prompt_chunk = cache_config
            .sliding
            .as_ref()
            .map(|_| config.max_prefill_chunk_tokens);
        Self {
            waiting: VecDeque::new(),
            running: VecDeque::new(),
            kv_cache_manager: Arc::new(tokio::sync::Mutex::new({
                let manager = KVCacheManager::new(
                    cache_config.num_gpu_blocks,
                    cache_config.block_size,
                    true,
                    cache_config.kv_cache_group_ids.clone(),
                );
                match &cache_config.sliding {
                    Some(pool) => manager.with_sliding(
                        pool.blocks,
                        pool.keep_blocks(config.max_prefill_chunk_tokens, cache_config.block_size),
                        pool.window,
                    ),
                    None => manager,
                }
            })),
            block_size: cache_config.block_size,
            config,
            prefix_caching_enabled: true,
            requires_uniform_prompt_batch: true,
            requires_uniform_completion_batch: true,
            requires_uniform_media_batch: false,
            supports_packed_prefill: false,
            prefill_has_per_sequence_state: false,
            scheduler_visible_prompt_chunks: false,
            sliding_prompt_chunk,
            prompt_chunks_require_block_alignment: false,
            prompt_activations_admitted: false,
            mixed_paged_steps: false,
            latency_chunk,
            latency_checked: None,
            prefix_policy: SpeculativePrefixCheckpointPolicy::default(),
            decode_steps_since_prefill: 0,
            prompt_admission_epoch: false,
            waiting_prompt_preemption_enabled: true,
            next_prompt_sequence_id: None,
            completion_cursor: 0,
            seq_block_hashes: HashMap::new(),
            seq_block_hash_revisions: HashMap::new(),
            waiting_counts: HashMap::new(),
            finished_recurrent_slots: Vec::new(),
            preempted_sequence_ids: Vec::new(),
        }
    }

    fn prompt_chunk_size(&self, batch_size: usize, latency_bounded: bool) -> Option<usize> {
        (batch_size > 0).then(|| {
            let chunk_size = (self.prefill_token_budget(latency_bounded) / batch_size).max(1);
            let chunk_size = if self.scheduler_visible_prompt_chunks && latency_bounded {
                chunk_size.min(self.latency_chunk_tokens())
            } else {
                chunk_size
            };
            self.sliding_prompt_chunk
                .map_or(chunk_size, |cap| chunk_size.min(cap))
        })
    }

    fn prefill_token_budget(&self, latency_bounded: bool) -> usize {
        if self.scheduler_visible_prompt_chunks && latency_bounded {
            if self.prompt_admission_epoch {
                return self.config.max_num_batched_tokens;
            }
            self.config
                .max_num_batched_tokens
                .min(self.latency_chunk_tokens())
        } else {
            self.config.max_num_batched_tokens
        }
    }

    fn update_prompt_admission_epoch(&mut self) {
        let has_running_prompt = self
            .running
            .iter()
            .any(|seq| get_mut_arcmutex!(seq).is_prompt());
        let has_prompt = has_running_prompt || !self.waiting.is_empty();
        if !has_prompt && self.decode_steps_since_prefill > 0 {
            self.prompt_admission_epoch = false;
        } else if !self
            .running
            .iter()
            .any(|seq| get_mut_arcmutex!(seq).is_completion())
        {
            self.prompt_admission_epoch = true;
        }
    }

    fn select_recurrent_prompt_batch(
        &mut self,
        candidates: VecDeque<Arc<Mutex<Sequence>>>,
        rotation_candidates: &VecDeque<Arc<Mutex<Sequence>>>,
        latency_bounded: bool,
    ) -> PromptBatch {
        let token_budget = self.prefill_token_budget(latency_bounded);
        // the chunk bounds a step's stall of the decodes beside it; with none, admission bounds its memory instead
        let chunk_size = if latency_bounded || !self.prompt_activations_admitted {
            self.latency_chunk_tokens().min(token_budget)
        } else {
            token_budget.min(LONE_PROMPT_CHUNK_TOKENS.max(self.config.max_prefill_chunk_tokens))
        };
        let chunk_size = self
            .sliding_prompt_chunk
            .map_or(chunk_size, |cap| chunk_size.min(cap));
        let chunk_plans = candidates
            .iter()
            .map(|seq| {
                let seq = get_mut_arcmutex!(seq);
                self.build_prompt_chunks(&seq, chunk_size)
            })
            .collect::<Vec<_>>();
        let first_is_final = chunk_plans.first().is_some_and(|plan| plan.len() == 1);
        let require_uniform_query_len = self.requires_uniform_prompt_batch
            || !self.supports_packed_prefill
            || (self.prompt_chunks_use_block_alignment() && !first_is_final);
        let plan_indices = vec![0; chunk_plans.len()];
        let (active_indices, _, _) =
            next_prompt_chunk_group(&plan_indices, &chunk_plans, require_uniform_query_len)
                .expect("running prompt has uncomputed tokens");

        let frontier_start = self.prompt_admission_epoch.then(|| chunk_plans[0][0].start);
        let mut scheduled = VecDeque::new();
        let mut scheduled_chunks = Vec::new();
        let mut scheduled_tokens = 0usize;
        for index in active_indices {
            let chunk = chunk_plans[index][0];
            if frontier_start.is_some_and(|start| chunk.start != start) {
                continue;
            }
            let chunk_tokens = chunk.end - chunk.start;
            if !scheduled.is_empty() && scheduled_tokens.saturating_add(chunk_tokens) > token_budget
            {
                break;
            }
            scheduled_tokens = scheduled_tokens.saturating_add(chunk_tokens);
            scheduled.push_back(candidates[index].clone());
            scheduled_chunks.push(chunk);
        }
        let chunk_size = scheduled_chunks
            .iter()
            .map(|chunk| chunk.end - chunk.start)
            .max();
        self.advance_prompt_cursor(rotation_candidates, &scheduled);
        PromptBatch {
            scheduled,
            chunk_size,
            chunks: Some(scheduled_chunks),
        }
    }

    fn build_prompt_chunks(&self, seq: &Sequence, chunk_size: usize) -> Vec<PromptChunkPlan> {
        let block_align = self
            .prompt_chunks_use_block_alignment()
            .then_some(self.block_size);
        build_prompt_chunk_plan(
            seq.get_toks().len(),
            seq.num_computed_tokens(),
            chunk_size,
            block_align,
            self.prefix_policy.replay_for(),
            seq.mm_features(),
            seq.checkpoint_hints(),
        )
    }

    /// The prompt chunk of `seq` from `computed` on that takes the most of the sliding pool, with the blocks it takes and
    /// the pool's. An image or a clip goes in whole wherever the other chunks end, so its chunk is known beforehand.
    fn widest_sliding_chunk(&self, seq: &Sequence, computed: usize) -> Option<WideSlidingChunk> {
        if seq.mm_features().is_empty() {
            return None;
        }
        let chunks = build_prompt_chunk_plan(
            seq.get_toks().len(),
            computed,
            self.sliding_prompt_chunk?,
            None,
            self.prefix_policy.replay_for(),
            seq.mm_features(),
            seq.checkpoint_hints(),
        );
        let kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        chunks
            .into_iter()
            .filter_map(|chunk| {
                let (blocks, limit) = kv_mgr.sliding_chunk_blocks(chunk.start, chunk.end)?;
                Some(WideSlidingChunk {
                    tokens: chunk.end - chunk.start,
                    blocks,
                    limit,
                    window: kv_mgr.sliding_window()?,
                })
            })
            .max_by_key(|chunk| chunk.blocks)
    }

    // blocks for a waiting prompt behind its prefix hit, `sliding_blocks` of them due in the sliding pool; false when
    // it has to wait for some
    fn allocate_prompt(&self, prompt: &PromptAllocation<'_>) -> bool {
        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        kv_mgr.reserve_sliding(prompt.seq_id, prompt.sliding_blocks);
        let allocated = if prompt.lazy {
            kv_mgr
                .reserve_prompt(prompt.seq_id, prompt.num_tokens, prompt.computed_blocks)
                .is_some()
        } else {
            kv_mgr
                .allocate_slots(prompt.seq_id, prompt.num_tokens, prompt.computed_blocks)
                .is_some()
        };
        if !allocated {
            kv_mgr.reserve_sliding(prompt.seq_id, 0);
        }
        allocated
    }

    fn prompt_chunks_use_block_alignment(&self) -> bool {
        self.prompt_chunks_require_block_alignment && self.prefix_caching_enabled
    }

    fn supports_scheduler_visible_prompt_chunks(&self, seq: &Sequence) -> bool {
        self.scheduler_visible_prompt_chunks
            && !seq.return_raw_logits
            && matches!(seq.sequence_stepping_type(), SeqStepType::PromptAndDecode)
            && !seq.has_suffix_only_prefill_toks()
            && !((seq.has_images() || seq.has_audios() || seq.has_videos())
                && seq.mm_features().is_empty())
    }

    /// Running decodes join a scheduler-visible prompt batch as one-token final chunks: their last sampled token is the
    /// chunk, the rest of the sequence its cached prefix. A row whose slot does not fit waits for the next step.
    fn add_mixed_decode_rows(&mut self, batch: &mut PromptBatch) {
        let Some(chunks) = batch.chunks.as_mut() else {
            metrics::counter!(MIXED_DECODE_SKIPS_METRIC, "reason" => "unchunked").increment(1);
            return;
        };
        let scheduled = batch
            .scheduled
            .iter()
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect::<HashSet<_>>();
        let decoding = self
            .running
            .iter()
            .filter(|seq| {
                let seq = get_mut_arcmutex!(seq);
                if scheduled.contains(seq.id()) {
                    return false;
                }
                let skip = if seq.num_uncomputed_tokens() > 1 {
                    Some("still_prompting")
                } else if seq.active_staged_speculative_len() != 0 {
                    Some("speculative")
                } else if !seq.is_completion()
                    || seq.return_raw_logits
                    || seq.has_images()
                    || seq.has_audios()
                    || seq.has_videos()
                {
                    Some("other")
                } else {
                    None
                };
                if let Some(reason) = skip {
                    metrics::counter!(MIXED_DECODE_SKIPS_METRIC, "reason" => reason).increment(1);
                }
                skip.is_none()
            })
            .cloned()
            .collect::<Vec<_>>();
        if decoding.is_empty() {
            metrics::counter!(MIXED_DECODE_SKIPS_METRIC, "reason" => "no_decode_running")
                .increment(1);
        }
        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        for seq in decoding {
            let (seq_id, len, uncomputed) = {
                let seq = get_mut_arcmutex!(seq);
                (*seq.id(), seq.len(), seq.num_uncomputed_tokens())
            };
            // the decode step's own reservation: a sequence that counts its last token computed needs one slot past it
            let slots = if uncomputed > 0 { len } else { len + 1 };
            if kv_mgr.allocate_slots(seq_id, slots, &[]).is_none() {
                metrics::counter!(MIXED_DECODE_SKIPS_METRIC, "reason" => "no_slots").increment(1);
                continue;
            }
            chunks.push(PromptChunkPlan {
                start: len - 1,
                end: len,
                attention_policy:
                    crate::paged_attention::block_hash::MultimodalAttentionPolicy::Causal,
            });
            batch.scheduled.push_back(seq);
            metrics::counter!(MIXED_DECODE_ROWS_METRIC).increment(1);
        }
    }

    fn materialize_prompt_chunks(&self, batch: &PromptBatch) {
        let Some(chunks) = batch.chunks.as_ref() else {
            return;
        };
        assert_eq!(batch.scheduled.len(), chunks.len());
        let allocations = batch
            .scheduled
            .iter()
            .zip(chunks)
            .map(|(seq, chunk)| (*get_mut_arcmutex!(seq).id(), chunk.end))
            .collect::<Vec<_>>();
        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        for (seq_id, allocation_end) in allocations {
            kv_mgr
                .allocate_slots(seq_id, allocation_end, &[])
                .expect("reserved prompt chunk must fit in the KV cache");
        }
    }

    fn select_prompt_batch(
        &mut self,
        mut candidates: VecDeque<Arc<Mutex<Sequence>>>,
    ) -> PromptBatch {
        if candidates.is_empty() {
            self.next_prompt_sequence_id = None;
            return PromptBatch {
                scheduled: VecDeque::new(),
                chunk_size: None,
                chunks: None,
            };
        }
        if let Some(position) = self.next_prompt_sequence_id.and_then(|sequence_id| {
            candidates
                .iter()
                .position(|seq| *get_mut_arcmutex!(seq).id() == sequence_id)
        }) {
            candidates.rotate_left(position);
        }
        let rotation_candidates = candidates.clone();
        let first = candidates
            .front()
            .expect("non-empty prompt candidates disappeared");
        let first = get_mut_arcmutex!(first);
        let scheduler_visible = self.supports_scheduler_visible_prompt_chunks(&first);
        let first_modality = modality_signature(&first);
        let first_offset = first.token_offset();
        let first_cursor = first.num_computed_tokens();
        drop(first);
        let latency_bounded = self
            .running
            .iter()
            .any(|seq| get_mut_arcmutex!(seq).is_completion());
        let mut candidates = candidates
            .into_iter()
            .filter(|seq| {
                let seq = get_mut_arcmutex!(seq);
                self.supports_scheduler_visible_prompt_chunks(&seq) == scheduler_visible
                    && (!(self.requires_uniform_prompt_batch || self.requires_uniform_media_batch)
                        || modality_signature(&seq) == first_modality)
                    && (!self.requires_uniform_prompt_batch
                        || (seq.token_offset() == first_offset
                            && (!scheduler_visible || seq.num_computed_tokens() == first_cursor)))
            })
            .collect::<VecDeque<_>>();
        if scheduler_visible && self.prefill_has_per_sequence_state {
            return self.select_recurrent_prompt_batch(
                candidates,
                &rotation_candidates,
                latency_bounded,
            );
        }
        if scheduler_visible {
            candidates.truncate(self.prefill_token_budget(latency_bounded));
        }

        if !scheduler_visible {
            let require_uniform_length = self.requires_uniform_prompt_batch
                || candidates.iter().any(|seq| {
                    let seq = get_mut_arcmutex!(seq);
                    seq.return_raw_logits || seq.prefix_cache_len() > 0
                });
            let scheduled = self.bucket_and_preempt_sequences(
                candidates,
                BatchKind::Prompt,
                require_uniform_length,
            );
            // scheduler-visible chunks leave this path whole, but a scoring prompt never takes them: it runs in the
            // prefill chunks the activations were sized for, or a long one is one forward that does not fit
            let scoring = scheduled
                .iter()
                .any(|seq| get_mut_arcmutex!(seq).return_raw_logits);
            let chunk_size = if !self.scheduler_visible_prompt_chunks {
                self.prompt_chunk_size(scheduled.len(), false)
            } else if scoring {
                Some((self.config.max_prefill_chunk_tokens / scheduled.len()).max(1))
            } else {
                self.sliding_prompt_chunk
            };
            self.advance_prompt_cursor(&rotation_candidates, &scheduled);
            return PromptBatch {
                scheduled,
                chunk_size,
                chunks: None,
            };
        }

        let pack_prompt_spans = self.supports_packed_prefill
            && !self.requires_uniform_prompt_batch
            && candidates.iter().all(|seq| {
                let seq = get_mut_arcmutex!(seq);
                modality_signature(&seq) == 0
            });
        let chunk_size = self
            .prompt_chunk_size(
                if pack_prompt_spans {
                    1
                } else {
                    candidates.len()
                },
                latency_bounded,
            )
            .unwrap();
        let chunk_plans = candidates
            .iter()
            .map(|seq| {
                let seq = get_mut_arcmutex!(seq);
                self.build_prompt_chunks(&seq, chunk_size)
            })
            .collect::<Vec<_>>();
        let plan_indices = vec![0; chunk_plans.len()];
        let require_uniform_query_len = self.requires_uniform_prompt_batch
            || !self.supports_packed_prefill
            || self.prompt_chunks_use_block_alignment();
        let (active_indices, _, is_final) =
            next_prompt_chunk_group(&plan_indices, &chunk_plans, require_uniform_query_len)
                .expect("running prompt has uncomputed tokens");

        let mut scheduled = VecDeque::with_capacity(active_indices.len());
        let mut scheduled_chunks = Vec::with_capacity(active_indices.len());
        let token_budget = self.prefill_token_budget(latency_bounded);
        let packed_token_budget = pack_prompt_spans
            && is_final
            && active_indices
                .iter()
                .all(|index| chunk_plans[*index][0].start == 0);
        let mut scheduled_tokens = 0usize;
        let mut max_query_tokens = 0usize;
        for index in active_indices {
            let chunk = chunk_plans[index][0];
            let chunk_tokens = chunk.end - chunk.start;
            let next_max_query_tokens = max_query_tokens.max(chunk_tokens);
            let next_tokens = if packed_token_budget {
                scheduled_tokens.saturating_add(chunk_tokens)
            } else {
                next_max_query_tokens.saturating_mul(scheduled.len() + 1)
            };
            if pack_prompt_spans && next_tokens > token_budget {
                break;
            }
            scheduled_tokens = scheduled_tokens.saturating_add(chunk_tokens);
            max_query_tokens = next_max_query_tokens;
            scheduled.push_back(candidates[index].clone());
            scheduled_chunks.push(chunk);
        }
        self.advance_prompt_cursor(&rotation_candidates, &scheduled);
        PromptBatch {
            scheduled,
            chunk_size: Some(chunk_size),
            chunks: Some(scheduled_chunks),
        }
    }

    fn advance_prompt_cursor(
        &mut self,
        candidates: &VecDeque<Arc<Mutex<Sequence>>>,
        scheduled: &VecDeque<Arc<Mutex<Sequence>>>,
    ) {
        self.next_prompt_sequence_id = candidates
            .iter()
            .find(|candidate| {
                let candidate_id = *get_mut_arcmutex!(candidate).id();
                scheduled
                    .iter()
                    .all(|seq| *get_mut_arcmutex!(seq).id() != candidate_id)
            })
            .map(|seq| *get_mut_arcmutex!(seq).id());
    }

    fn completion_is_due(&self) -> bool {
        let has_completion = self
            .running
            .iter()
            .any(|seq| get_mut_arcmutex!(seq).is_completion());
        if !has_completion {
            return false;
        }
        let running_prompt_tokens = self
            .running
            .iter()
            .filter_map(|seq| {
                let seq = get_mut_arcmutex!(seq);
                seq.is_prompt().then(|| seq.num_uncomputed_tokens())
            })
            .sum::<usize>();
        if running_prompt_tokens > 0
            && running_prompt_tokens <= self.prefill_token_budget(true)
            && self.decode_steps_since_prefill > 0
        {
            return false;
        }

        let has_running_prompt = running_prompt_tokens > 0;
        let has_waiting_prompt = !self.waiting.is_empty();
        if !has_running_prompt
            && has_waiting_prompt
            && self.running.len() < self.config.max_num_seqs
            && self.waiting_prompt_fits_free_blocks()
            && self.decode_steps_since_prefill > 0
        {
            return false;
        }

        let has_prompt = has_running_prompt || has_waiting_prompt;
        // a latency target bounds each prompt step instead, so a decode waits one step at most
        let max_decode_steps =
            if self.prompt_admission_epoch || self.config.decode_latency_target.is_some() {
                1
            } else {
                self.config.max_decode_steps_before_prefill
            };
        !has_prompt || self.decode_steps_since_prefill < max_decode_steps
    }

    fn waiting_prompt_fits_free_blocks(&self) -> bool {
        let Some(prompt) = self.waiting.front() else {
            return false;
        };
        let prompt_blocks = get_mut_arcmutex!(prompt)
            .get_toks()
            .len()
            .div_ceil(self.block_size);
        let decode_reserve = self
            .running
            .iter()
            .filter(|seq| get_mut_arcmutex!(seq).is_completion())
            .count();
        prompt_blocks.saturating_add(decode_reserve)
            <= get_mut_arcmutex!(self.kv_cache_manager).num_unreserved_blocks()
    }

    fn completion_token_cost(seq: &Sequence) -> usize {
        seq.num_uncomputed_tokens()
            .saturating_add(seq.active_staged_speculative_len())
            .max(1)
    }

    fn completion_batch_indices(
        rows: &[Arc<Mutex<Sequence>>],
        cursor: usize,
        token_budget: usize,
    ) -> (Vec<usize>, usize) {
        if rows.is_empty() {
            return (Vec::new(), cursor);
        }

        let len = rows.len();
        let start = cursor % len;
        let staged_width = get_mut_arcmutex!(rows[start]).active_staged_speculative_len();
        let mut remaining_tokens = token_budget;
        let mut selected = Vec::with_capacity(len);
        let mut last_selected = start;

        for offset in 0..len {
            let index = (start + offset) % len;
            let seq = get_mut_arcmutex!(rows[index]);
            if seq.active_staged_speculative_len() != staged_width {
                continue;
            }
            let token_cost = Self::completion_token_cost(&seq);
            drop(seq);
            if token_cost <= remaining_tokens || selected.is_empty() {
                remaining_tokens = remaining_tokens.saturating_sub(token_cost);
                selected.push(index);
                last_selected = index;
            }
        }

        (selected, (last_selected + 1) % len)
    }

    fn live_completion_rows(&self) -> Vec<Arc<Mutex<Sequence>>> {
        let mut rows = self
            .running
            .iter()
            .filter(|seq| get_mut_arcmutex!(seq).is_completion())
            .cloned()
            .collect::<Vec<_>>();
        rows.sort_by_key(|seq| get_mut_arcmutex!(seq).timestamp());
        rows
    }

    fn can_continue_decode_batch_inner(
        &self,
        sequence_ids: &[usize],
        terminate_all_pending: bool,
    ) -> bool {
        if sequence_ids.is_empty() || terminate_all_pending || !self.completion_is_due() {
            return false;
        }

        let rows = self.live_completion_rows();
        let (selected, _) = Self::completion_batch_indices(
            &rows,
            self.completion_cursor,
            self.config.max_num_batched_tokens,
        );
        selected.len() == sequence_ids.len()
            && selected
                .iter()
                .zip(sequence_ids)
                .all(|(&index, id)| *get_mut_arcmutex!(rows[index]).id() == *id)
    }

    fn record_decode_step(&mut self) {
        self.decode_steps_since_prefill = self
            .decode_steps_since_prefill
            .saturating_add(1)
            .min(self.config.max_decode_steps_before_prefill);
    }

    fn select_completion_batch(&mut self) -> Vec<Arc<Mutex<Sequence>>> {
        let rows = self.running.iter().cloned().collect::<Vec<_>>();
        let (selected, next_cursor) = Self::completion_batch_indices(
            &rows,
            self.completion_cursor,
            self.config.max_num_batched_tokens,
        );
        self.completion_cursor = next_cursor;
        selected
            .into_iter()
            .map(|index| rows[index].clone())
            .collect()
    }

    fn finish_ignored_sequence(
        &mut self,
        seq: Arc<Mutex<Sequence>>,
        response: Response,
        recurrent_state_released: bool,
    ) {
        let (seq_id, responder, recurrent_state_idx) = {
            let mut seq_guard = get_mut_arcmutex!(seq);
            seq_guard.set_state(SequenceState::FinishedIgnored);
            let recurrent_state_idx = seq_guard.recurrent_state_idx();
            if recurrent_state_released {
                seq_guard.set_recurrent_state_idx(None);
            }
            (*seq_guard.id(), seq_guard.responder(), recurrent_state_idx)
        };

        if let Some(slot_idx) = recurrent_state_idx
            && !recurrent_state_released
        {
            self.finished_recurrent_slots.push((seq_id, slot_idx));
        }

        self.waiting_counts.remove(&seq_id);
        self.seq_block_hashes.remove(&seq_id);
        self.seq_block_hash_revisions.remove(&seq_id);
        get_mut_arcmutex!(self.kv_cache_manager).free(seq_id);

        if responder.try_send(response).is_err() {
            warn!("Failed to deliver scheduling error for sequence {seq_id}");
        }
    }

    /// Set whether prefix caching is enabled. This also updates the KV cache manager.
    pub fn set_prefix_caching_enabled_sync(&mut self, enabled: bool) {
        self.prefix_caching_enabled = enabled;
        if enabled {
            info!(
                "Prefix caching enabled (block-level, PagedAttention). Expect higher multi-turn throughput for both text and multimodal."
            );
        }
    }

    fn block_hash_update(
        &self,
        seq_id: usize,
        num_tokens: usize,
        revision: u64,
    ) -> Option<BlockHashUpdate> {
        let num_full_blocks = num_tokens / self.block_size;
        match (
            self.seq_block_hash_revisions.get(&seq_id),
            self.seq_block_hashes.get(&seq_id),
        ) {
            (Some(known_revision), Some(hashes)) if *known_revision == revision => {
                (hashes.len() < num_full_blocks).then_some(BlockHashUpdate::Append)
            }
            _ => Some(BlockHashUpdate::Rebuild),
        }
    }

    /// Compute or update block hashes for a sequence.
    ///
    /// `mm_features`: per-item multimodal feature positions. Each feature's content hash
    /// is included only in blocks whose token range overlaps with that feature's placeholder
    /// tokens, ensuring that adding a new image at the end of a conversation doesn't
    /// invalidate hashes for earlier (unchanged) blocks.
    fn ensure_block_hashes(
        &mut self,
        seq_id: usize,
        tokens: &[u32],
        mm_features: &[MultiModalFeature],
        hash_keys: Vec<inference_nn::paged_attention::block_hash::ExtraHashKey>,
        revision: u64,
    ) {
        let Some(update) = self.block_hash_update(seq_id, tokens.len(), revision) else {
            return;
        };
        match update {
            BlockHashUpdate::Rebuild => {
                self.seq_block_hashes.insert(
                    seq_id,
                    compute_block_hashes(tokens, self.block_size, mm_features, &hash_keys),
                );
                self.seq_block_hash_revisions.insert(seq_id, revision);
            }
            BlockHashUpdate::Append => {
                let hashes = self
                    .seq_block_hashes
                    .get_mut(&seq_id)
                    .expect("append requires existing block hashes");
                let new_hashes = compute_new_block_hashes(
                    tokens,
                    self.block_size,
                    hashes,
                    mm_features,
                    &hash_keys,
                );
                hashes.extend(new_hashes);
            }
        }
    }

    /// Select the oldest compatible bucket and preempt the other sequences.
    fn bucket_and_preempt_sequences(
        &mut self,
        sequences: VecDeque<Arc<Mutex<Sequence>>>,
        batch_kind: BatchKind,
        require_uniform_length: bool,
    ) -> VecDeque<Arc<Mutex<Sequence>>> {
        if sequences.len() <= 1 {
            return sequences;
        }

        let mut keyed_sequences = Vec::with_capacity(sequences.len());
        let mut first_key = None;

        for seq in sequences {
            let seq_guard = get_mut_arcmutex!(seq);
            let effective_len = match (batch_kind, require_uniform_length) {
                (BatchKind::Prompt, false) if self.supports_packed_prefill => 0,
                (BatchKind::Prompt, false) => seq_guard.len().div_ceil(RAGGED_PROMPT_BUCKET_TOKENS),
                (BatchKind::Prompt, true) => {
                    seq_guard.len().saturating_sub(seq_guard.prefix_cache_len())
                }
                (BatchKind::Completion, false) => 0,
                (BatchKind::Completion, true) => seq_guard.len(),
            };
            let key: BucketKey = (
                effective_len,
                if matches!(batch_kind, BatchKind::Prompt) {
                    seq_guard.prefix_cache_len()
                } else {
                    0
                },
                seq_guard.return_raw_logits.then_some(*seq_guard.id()),
                if self.requires_uniform_media_batch
                    || require_uniform_length && matches!(batch_kind, BatchKind::Prompt)
                {
                    modality_signature(&seq_guard)
                } else {
                    0
                },
                seq_guard.token_offset(),
            );
            drop(seq_guard);

            first_key.get_or_insert(key);
            keyed_sequences.push((key, seq));
        }

        let first_key = first_key.unwrap();
        let mut selected = VecDeque::new();
        let mut rejected = Vec::new();
        for (key, seq) in keyed_sequences {
            if key == first_key {
                selected.push_back(seq);
            } else {
                rejected.push(seq);
            }
        }

        if rejected.is_empty() {
            return selected;
        }

        let ids_to_preempt: Vec<_> = rejected
            .iter()
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect();
        for seq in rejected.into_iter().rev() {
            self._preempt(seq);
        }

        self.running
            .retain(|seq| !ids_to_preempt.contains(get_mut_arcmutex!(seq).id()));

        selected
    }

    fn reject_front_of_waiting(
        &mut self,
        reason: String,
        metric_reason: &'static str,
        prefix_validator: &mut Option<&mut dyn PagedPrefixCacheValidator>,
    ) {
        warn!("{reason}");
        self.finish_front_of_waiting(
            Response::ValidationError(reason.into()),
            metric_reason,
            prefix_validator,
        );
    }

    fn fail_front_of_waiting(
        &mut self,
        reason: String,
        metric_reason: &'static str,
        prefix_validator: &mut Option<&mut dyn PagedPrefixCacheValidator>,
    ) {
        warn!("{reason}");
        self.finish_front_of_waiting(
            Response::InternalError(reason.into()),
            metric_reason,
            prefix_validator,
        );
    }

    fn finish_front_of_waiting(
        &mut self,
        response: Response,
        metric_reason: &'static str,
        prefix_validator: &mut Option<&mut dyn PagedPrefixCacheValidator>,
    ) {
        metrics::counter!("inference_sequences_rejected_total", "reason" => metric_reason)
            .increment(1);
        let seq = self.waiting.pop_front().unwrap();
        let (sequence_id, recurrent_state_idx) = {
            let seq = get_mut_arcmutex!(seq);
            (*seq.id(), seq.recurrent_state_idx())
        };
        let recurrent_state_released = if let (Some(slot_idx), Some(validator)) =
            (recurrent_state_idx, prefix_validator.as_mut())
        {
            match validator.release_recurrent_state(sequence_id, slot_idx) {
                Ok(_) => true,
                Err(err) => {
                    tracing::error!(
                        "Failed to release recurrent state for sequence {sequence_id}: {err}"
                    );
                    false
                }
            }
        } else {
            false
        };
        self.finish_ignored_sequence(seq, response, recurrent_state_released);
    }

    fn enforce_completion_compatibility(&mut self) {
        let running = std::mem::take(&mut self.running);
        self.running = self.bucket_and_preempt_sequences(
            running,
            BatchKind::Completion,
            self.requires_uniform_completion_batch,
        );
    }

    /// Whether `seq` starts with the full blocks of a reply warm-up still running, whose snapshot it should wait for.
    fn awaits_reply_warmup(&self, seq: &Arc<Mutex<Sequence>>) -> bool {
        let seq = get_mut_arcmutex!(seq);
        if seq.is_prefix_warmup() {
            return false;
        }
        let toks = seq.get_toks();
        self.running.iter().chain(self.waiting.iter()).any(|other| {
            let Ok(other) = other.try_lock() else {
                return false;
            };
            if !other.is_prefix_warmup() || other.is_finished_paged_attn() {
                return false;
            }
            let warmed = other.get_toks();
            let blocks = warmed.len().saturating_sub(1) / self.block_size * self.block_size;
            blocks > 0 && toks.len() > blocks && toks[..blocks] == warmed[..blocks]
        })
    }

    // Register newly-full blocks of running prompts before the next chunk's `advance_sliding` releases blocks past the
    // sliding window unhashed.
    fn cache_running_prompt_blocks(&mut self) {
        if !self.prefix_caching_enabled {
            return;
        }
        let running = self.running.iter().cloned().collect::<Vec<_>>();
        for seq in running {
            let seq_guard = get_mut_arcmutex!(seq);
            if !seq_guard.is_prompt() {
                continue;
            }
            let seq_id = *seq_guard.id();
            let num_computed_tokens = seq_guard.num_computed_tokens();
            self.ensure_block_hashes(
                seq_id,
                seq_guard.get_toks(),
                seq_guard.mm_features(),
                seq_guard.block_hash_keys(),
                seq_guard.block_hash_revision(),
            );
            drop(seq_guard);
            if let Some(block_hashes) = self.seq_block_hashes.get(&seq_id) {
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                kv_mgr.cache_blocks(seq_id, block_hashes, num_computed_tokens);
            }
        }
    }

    pub fn schedule(
        &mut self,
        logger: &IntervalLogger,
        mut prefix_validator: Option<&mut dyn PagedPrefixCacheValidator>,
    ) -> PagedAttentionSchedulerOutput {
        self.cache_running_prompt_blocks();
        for seq in &self.running {
            let seq = get_mut_arcmutex!(seq);
            if seq.is_prompt() && seq.num_computed_tokens() == seq.len() {
                seq.set_state(SequenceState::RunningCompletion);
            }
        }
        self.update_prompt_admission_epoch();
        self.adapt_latency_chunk();
        let mut scheduled: VecDeque<Arc<Mutex<Sequence>>> = VecDeque::new();
        let mut for_waiting_again: VecDeque<Arc<Mutex<Sequence>>> = VecDeque::new();
        let completion_due = self.completion_is_due();
        if !completion_due {
            scheduled.extend(
                self.running
                    .iter()
                    .filter(|seq| get_mut_arcmutex!(seq).is_prompt())
                    .cloned(),
            );
        }
        while !completion_due && !self.waiting.is_empty() {
            let mut ignore_reason = None;
            let seq = self.waiting.front().unwrap().clone();

            if self.running.len() >= self.config.max_num_seqs
                || scheduled.len() >= self.config.max_num_batched_tokens
            {
                break;
            }

            let seq_guard = get_mut_arcmutex!(seq);
            let seq_id = *seq_guard.id();
            let num_tokens = seq_guard.get_toks().len();
            let return_raw_logits = seq_guard.return_raw_logits;
            let new_seq_modality = modality_signature(&seq_guard);
            let lazy_prompt_allocation = self.supports_scheduler_visible_prompt_chunks(&seq_guard);
            drop(seq_guard);

            // Reject prompts that can never fit instead of waiting out the starvation timeout.
            let total_token_capacity =
                get_mut_arcmutex!(self.kv_cache_manager).num_usable_blocks() * self.block_size;
            if num_tokens > total_token_capacity {
                self.reject_front_of_waiting(
                    format!(
                        "Sequence {seq_id} with {num_tokens} tokens exceeds the total KV cache \
                         capacity of {total_token_capacity} tokens."
                    ),
                    "over_total_capacity",
                    &mut prefix_validator,
                );
                continue;
            }

            // a reply prefilled ahead of its next turn leaves the snapshot this prompt resumes from; prefilling the
            // reply here too would do that work twice
            if self.prefix_caching_enabled && self.awaits_reply_warmup(&seq) {
                let seq = self.waiting.pop_front().unwrap();
                for_waiting_again.push_back(seq);
                continue;
            }

            if (self.requires_uniform_prompt_batch || self.requires_uniform_media_batch)
                && !scheduled.is_empty()
                && modality_signature(&*get_mut_arcmutex!(scheduled[0])) != new_seq_modality
            {
                let seq = self.waiting.pop_front().unwrap();
                for_waiting_again.push_back(seq);
                continue;
            }

            let seq_guard = get_mut_arcmutex!(seq);
            let block_hash_revision = seq_guard.block_hash_revision();
            self.ensure_block_hashes(
                seq_id,
                seq_guard.get_toks(),
                seq_guard.mm_features(),
                seq_guard.block_hash_keys(),
                block_hash_revision,
            );
            drop(seq_guard);
            let block_hashes = self
                .seq_block_hashes
                .get(&seq_id)
                .map(Vec::as_slice)
                .unwrap_or_default();

            // Look up prefix cache hits
            let kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
            // a recurrent checkpoint could shorten the hit past where the sliding pool holds its window
            let sliding_blocks_validation = kv_mgr.has_sliding() && prefix_validator.is_some();
            let mut computed = if self.prefix_caching_enabled
                && !return_raw_logits
                && !sliding_blocks_validation
            {
                kv_mgr.get_computed_blocks(block_hashes, num_tokens)
            } else {
                crate::paged_attention::kv_cache_manager::ComputedBlocks {
                    block_ids: Vec::new(),
                    num_computed_tokens: 0,
                }
            };
            drop(kv_mgr);

            // a hybrid model's validator shortens its hits; an attention-only one leaves its drafter the tokens it
            // rebuilds its window from here, applied once since `Suffix(w)` subtracts `w` rather than converging
            if prefix_validator.is_none() {
                let clamped = clamp_speculative_prefix_cache_hit(
                    computed.num_computed_tokens,
                    self.block_size,
                    self.prefix_policy.replay_for(),
                );
                if clamped < computed.num_computed_tokens {
                    computed.block_ids.truncate(clamped / self.block_size);
                    computed.num_computed_tokens = clamped;
                }
            }

            // the media clamps and the sliding window's each only shorten the hit: apply them until neither does
            loop {
                let clamped = {
                    let seq_guard = get_mut_arcmutex!(seq);
                    let clamped = clamp_prefix_cache_len_for_mm_features(
                        computed.num_computed_tokens,
                        self.block_size,
                        seq_guard.mm_features(),
                    );
                    clamp_prefix_cache_hit_len(clamped, self.block_size, seq_guard.mm_features())
                };
                let clamped = (clamped / self.block_size).min(
                    get_mut_arcmutex!(self.kv_cache_manager)
                        .sliding_prefix_blocks(&computed.block_ids[..clamped / self.block_size]),
                ) * self.block_size;
                if clamped >= computed.num_computed_tokens {
                    break;
                }
                computed.block_ids.truncate(clamped / self.block_size);
                computed.num_computed_tokens = clamped;
            }
            let matched_prefix_tokens = computed.num_computed_tokens;
            let mut prefix_validation: Option<PagedPrefixCacheValidation> = None;
            if let Some(validator) = prefix_validator.as_mut() {
                let seq_guard = get_mut_arcmutex!(seq);
                let validation = validator.validate_prefix_cache_hit(
                    &seq_guard,
                    block_hashes,
                    computed.num_computed_tokens,
                    self.block_size,
                );
                drop(seq_guard);
                let validation = match validation {
                    Ok(validation) => validation,
                    Err(err) => {
                        self.fail_front_of_waiting(
                            format!(
                                "Failed to prepare recurrent state for sequence {seq_id}: {err}"
                            ),
                            "recurrent_state",
                            &mut prefix_validator,
                        );
                        continue;
                    }
                };
                let valid_tokens = validation.valid_tokens();
                if valid_tokens < computed.num_computed_tokens {
                    let valid_blocks = valid_tokens / self.block_size;
                    computed.block_ids.truncate(valid_blocks);
                    computed.num_computed_tokens = valid_blocks * self.block_size;
                }
                prefix_validation = Some(validation);
            }

            let num_computed = computed.num_computed_tokens;
            if self.prefix_caching_enabled && !return_raw_logits {
                let next_block_cause = block_hashes
                    .get(matched_prefix_tokens / self.block_size)
                    .and_then(|hash| get_mut_arcmutex!(self.kv_cache_manager).eviction_cause(hash));
                report_prefix_lookup(PrefixLookup {
                    seq_id,
                    prompt_tokens: num_tokens,
                    matched: matched_prefix_tokens,
                    reused: num_computed,
                    block_size: self.block_size,
                    next_block_cause,
                    validation: prefix_validation.as_ref().map(|v| (v.reason(), v.cause())),
                });
            }
            let widest = self.widest_sliding_chunk(&*get_mut_arcmutex!(seq), num_computed);
            if let Some(chunk) = widest.as_ref().filter(|chunk| chunk.blocks > chunk.limit) {
                let block_size = self.block_size;
                self.reject_front_of_waiting(
                    format!(
                        "An image, video or recording of {} tokens is too long: with the attention window of {} tokens \
                         before it, it takes {} tokens of the sliding-window cache, which holds {}. Send a shorter one, \
                         or raise `--max-seqs` or `--max-prefill-chunk-tokens`, which enlarge that cache.",
                        chunk.tokens,
                        chunk.window,
                        chunk.blocks * block_size,
                        chunk.limit * block_size,
                    ),
                    "over_sliding_capacity",
                    &mut prefix_validator,
                );
                continue;
            }
            let computed_block_count = num_computed / self.block_size;
            let computed_blocks = &computed.block_ids[..computed_block_count];
            let allocation = PromptAllocation {
                seq_id,
                num_tokens,
                computed_blocks,
                sliding_blocks: widest.map_or(0, |chunk| chunk.blocks),
                lazy: lazy_prompt_allocation,
            };

            match self.allocate_prompt(&allocation) {
                true => {
                    // Reset waiting count on successful allocation
                    self.waiting_counts.remove(&seq_id);
                }
                false => {
                    // Not enough blocks, check starvation
                    let count = self.waiting_counts.entry(seq_id).or_insert(0);
                    *count += 1;

                    if *count > WAITING_TIMEOUT {
                        if !self.waiting_prompt_preemption_enabled {
                            break;
                        }
                        // A feasible sequence waits or evicts instead of failing on ordinary pressure.
                        let mut allocated = false;
                        loop {
                            let Some(seq_to_preempt) = self.running.pop_back() else {
                                break;
                            };
                            let preempted_id = *get_mut_arcmutex!(seq_to_preempt).id();
                            let waiting_seq = self.waiting.pop_front().unwrap();
                            self._preempt(seq_to_preempt);
                            self.waiting.push_front(waiting_seq);
                            scheduled.retain(|seq| *get_mut_arcmutex!(seq).id() != preempted_id);

                            if self.allocate_prompt(&allocation) {
                                allocated = true;
                                break;
                            }
                        }
                        if allocated {
                            self.waiting_counts.remove(&seq_id);
                        } else {
                            // This cannot fail after the capacity check and full preemption.
                            ignore_reason = Some(format!(
                                "Sequence {seq_id} with {num_tokens} tokens cannot be scheduled: \
                                 KV cache exhausted even after preempting all running sequences."
                            ));
                        }
                    } else {
                        break;
                    }
                }
            }

            if let Some(reason) = ignore_reason {
                self.fail_front_of_waiting(reason, "cache_exhausted", &mut prefix_validator);
                continue;
            }

            if let Some(validation) = prefix_validation {
                let mut seq_guard = get_mut_arcmutex!(seq);
                let commit_result = validation.commit(&mut seq_guard);
                drop(seq_guard);
                if let Err(err) = commit_result {
                    get_mut_arcmutex!(self.kv_cache_manager).free(seq_id);
                    self.fail_front_of_waiting(
                        format!("Failed to commit recurrent state for sequence {seq_id}: {err}"),
                        "recurrent_state",
                        &mut prefix_validator,
                    );
                    continue;
                }
            }

            metrics::counter!("inference_prefix_cache_tokens_matched_total").increment(
                u64::try_from(matched_prefix_tokens).expect("prefix length exceeds u64"),
            );
            metrics::counter!("inference_prefix_cache_tokens_reused_total")
                .increment(u64::try_from(num_computed).expect("prefix length exceeds u64"));
            if num_computed > 0 && get_mut_arcmutex!(seq).record_prefix_cache_hit() {
                logger.add_prefix_cache_hit();
            }
            let mut seq_guard = get_mut_arcmutex!(seq);
            seq_guard.set_state(SequenceState::RunningPrompt);
            seq_guard.set_prefix_cache_len(num_computed);
            seq_guard.set_num_computed_tokens(num_computed);
            drop(seq_guard);

            let seq = self.waiting.pop_front().unwrap();
            self.running.push_back(seq.clone());
            scheduled.push_back(seq);
        }
        self.waiting.extend(for_waiting_again);

        if !scheduled.is_empty() {
            let mut prompt_batch = self.select_prompt_batch(scheduled);
            self.materialize_prompt_chunks(&prompt_batch);
            if self.mixed_paged_steps {
                self.add_mixed_decode_rows(&mut prompt_batch);
            }

            let PromptBatch {
                scheduled,
                chunk_size: prompt_chunk_size,
                chunks: scheduled_prompt_chunks,
            } = prompt_batch;

            // Rebuild num_cached_tokens from the bucketed sequences.
            // prefix_cache_len was set per-sequence above, so this stays aligned
            // even after bucketing removes sequences from non-contiguous positions.
            let num_cached_tokens: Vec<usize> = scheduled
                .iter()
                .map(|seq| get_mut_arcmutex!(seq).prefix_cache_len())
                .collect();

            if !scheduled.is_empty() {
                logger.set_num_running(self.running.len());
                logger.set_num_waiting(self.waiting.len());
                self.publish_kv_block_metrics();
                self.decode_steps_since_prefill = 0;

                return PagedAttentionSchedulerOutput {
                    scheduled: scheduled.into_iter().collect(),
                    num_cached_tokens,
                    prompt_chunk_size,
                    scheduled_prompt_chunks,
                };
            }
        }

        // Reserve completion token slots, preempting lowest priority first.

        let all_running = std::mem::take(&mut self.running);
        let mut prompt_running = VecDeque::new();
        for seq in all_running {
            if get_mut_arcmutex!(seq).is_prompt() {
                prompt_running.push_back(seq);
            } else {
                self.running.push_back(seq);
            }
        }

        self.sort_running_by_priority_fcfs();

        let mut running: VecDeque<Arc<Mutex<Sequence>>> = VecDeque::new();
        while !self.running.is_empty() {
            let seq = self.running.pop_front().unwrap();
            let mut finished_with_break = false;

            let seq_guard = get_mut_arcmutex!(seq);
            let seq_id = *seq_guard.id();
            let staged_speculative = seq_guard.active_staged_speculative_len();
            let prompt_is_computed = seq_guard.num_uncomputed_tokens() <= 1;
            let num_tokens = if staged_speculative > 0 {
                seq_guard.len() + staged_speculative
            } else if seq_guard.num_uncomputed_tokens() > 0 {
                seq_guard.len()
            } else {
                seq_guard.len() + 1 // +1 for the new token to be generated
            };
            drop(seq_guard);

            // Try to allocate for the new token
            loop {
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                if kv_mgr.allocate_slots(seq_id, num_tokens, &[]).is_some() {
                    if prompt_is_computed {
                        kv_mgr.settle_sliding(seq_id);
                    }
                    break;
                }
                drop(kv_mgr);
                if !self.running.is_empty() {
                    let seq_to_preempt = self.running.pop_back().unwrap();
                    self._preempt(seq_to_preempt);
                } else {
                    self._preempt(seq.clone());
                    finished_with_break = true;
                    break;
                }
            }

            if !finished_with_break {
                let new_seq_modality = modality_signature(&*get_mut_arcmutex!(seq));
                if !self.requires_uniform_media_batch
                    || running.is_empty()
                    || modality_signature(&*get_mut_arcmutex!(running[0])) == new_seq_modality
                {
                    running.push_back(seq);
                } else {
                    self._preempt(seq);
                }
            }
        }
        self.running = running;

        self.enforce_completion_compatibility();

        self.running
            .iter()
            .for_each(|seq| get_mut_arcmutex!(seq).set_state(SequenceState::RunningCompletion));

        if TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
            self.running
                .iter()
                .chain(prompt_running.iter())
                .for_each(|seq| {
                    get_mut_arcmutex!(seq).set_state(SequenceState::Done(StopReason::Canceled))
                });
            TERMINATE_ALL_NEXT_STEP.store(false, Ordering::SeqCst);
            self.running.extend(prompt_running);
            logger.set_num_running(self.running.len());
            logger.set_num_waiting(self.waiting.len());
            self.publish_kv_block_metrics();
            return PagedAttentionSchedulerOutput {
                scheduled: Vec::new(),
                num_cached_tokens: Vec::new(),
                prompt_chunk_size: None,
                scheduled_prompt_chunks: None,
            };
        }

        // Eagerly cache any newly-full blocks so other requests can hit the prefix cache
        // sooner, rather than waiting until finish/preempt. cache_blocks is idempotent.
        if self.prefix_caching_enabled {
            let running = self.running.iter().cloned().collect::<Vec<_>>();
            for seq in running {
                let seq_guard = get_mut_arcmutex!(seq);
                let seq_id = *seq_guard.id();
                let num_computed_tokens = seq_guard.num_computed_tokens();
                self.ensure_block_hashes(
                    seq_id,
                    seq_guard.get_toks(),
                    seq_guard.mm_features(),
                    seq_guard.block_hash_keys(),
                    seq_guard.block_hash_revision(),
                );
                drop(seq_guard);
                if let Some(block_hashes) = self.seq_block_hashes.get(&seq_id) {
                    let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                    kv_mgr.cache_blocks(seq_id, block_hashes, num_computed_tokens);
                }
            }
        }

        self.record_decode_step();
        let scheduled = self.select_completion_batch();
        self.running.extend(prompt_running);
        logger.set_num_running(self.running.len());
        logger.set_num_waiting(self.waiting.len());
        self.publish_kv_block_metrics();

        PagedAttentionSchedulerOutput {
            scheduled,
            num_cached_tokens: Vec::new(), // No prefix cache for completion
            prompt_chunk_size: None,
            scheduled_prompt_chunks: None,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn publish_kv_block_metrics(&self) {
        let kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        let total = kv_mgr.num_usable_blocks();
        let active = kv_mgr.num_active_blocks();
        metrics::gauge!("inference_kv_cache_blocks_used").set(active as f64);
        metrics::gauge!("inference_kv_cache_blocks_total").set(total as f64);
        metrics::gauge!("inference_kv_cache_blocks_active").set(active as f64);
        metrics::gauge!("inference_kv_cache_blocks_reserved")
            .set(kv_mgr.num_reserved_blocks() as f64);
        metrics::gauge!("inference_kv_cache_blocks_available")
            .set(kv_mgr.num_unreserved_blocks() as f64);
        metrics::gauge!("inference_kv_cache_blocks_prefix_cached")
            .set(kv_mgr.num_prefix_cached_blocks() as f64);
        metrics::gauge!("inference_kv_cache_blocks_prefix_retained")
            .set(kv_mgr.num_retained_prefix_blocks() as f64);
    }

    pub fn free_finished_sequence_groups(&mut self) {
        let mut finished = Vec::new();
        let mut cacheable_finished = Vec::new();
        for seq in self.running.iter().chain(self.waiting.iter()) {
            let seq_guard = get_mut_arcmutex!(seq);
            if seq_guard.is_finished_paged_attn() {
                let id = *seq_guard.id();
                let num_computed_tokens = seq_guard.num_computed_tokens();
                if self.prefix_caching_enabled
                    && !matches!(seq_guard.getstate(), SequenceState::Error)
                    && num_computed_tokens >= self.block_size
                {
                    cacheable_finished.push((seq.clone(), id, num_computed_tokens));
                }
                finished.push(id);
            }
        }

        self.running
            .retain(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());
        self.waiting
            .retain(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());

        // Cache and free blocks for finished sequences
        if self.prefix_caching_enabled {
            for (seq, id, num_computed_tokens) in cacheable_finished {
                let seq_guard = get_mut_arcmutex!(seq);
                self.ensure_block_hashes(
                    id,
                    seq_guard.get_toks(),
                    seq_guard.mm_features(),
                    seq_guard.block_hash_keys(),
                    seq_guard.block_hash_revision(),
                );
                drop(seq_guard);
                let block_hashes = self
                    .seq_block_hashes
                    .get(&id)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                kv_mgr.cache_blocks(id, block_hashes, num_computed_tokens);
            }
        }

        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        for id in finished {
            kv_mgr.free(id);
            self.seq_block_hashes.remove(&id);
            self.seq_block_hash_revisions.remove(&id);
            self.waiting_counts.remove(&id);
        }
        drop(kv_mgr);
        self.finished_recurrent_slots.clear();
        self.publish_kv_block_metrics();
    }
}

impl PagedAttentionScheduler {
    fn _preempt(&mut self, seq: Arc<Mutex<Sequence>>) {
        let mut seq_guard = get_mut_arcmutex!(seq);
        // Don't resurrect sequences that are already in a terminal state
        if seq_guard.is_finished_paged_attn() {
            return;
        }
        metrics::counter!("inference_paged_preemptions_total").increment(1);
        if seq_guard.active_staged_speculative_len() > 0 {
            metrics::counter!("inference_speculative_staged_drops_total").increment(1);
        }
        seq_guard.set_state(SequenceState::Waiting);
        seq_guard.set_prefix_cache_len(0);
        seq_guard.clear_staged_speculative_tokens();
        let seq_id = *seq_guard.id();
        self.preempted_sequence_ids.push(seq_id);
        let num_computed_tokens = seq_guard.num_computed_tokens();

        self.ensure_block_hashes(
            seq_id,
            seq_guard.get_toks(),
            seq_guard.mm_features(),
            seq_guard.block_hash_keys(),
            seq_guard.block_hash_revision(),
        );
        seq_guard.set_num_computed_tokens(0);
        drop(seq_guard);

        let block_hashes = self
            .seq_block_hashes
            .get(&seq_id)
            .map(Vec::as_slice)
            .unwrap_or_default();

        // Cache all full blocks and free, blocks stay in cache for LRU reuse
        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        if self.prefix_caching_enabled {
            kv_mgr.cache_blocks(seq_id, block_hashes, num_computed_tokens);
        }
        kv_mgr.free(seq_id);
        drop(kv_mgr);

        self.waiting.push_front(seq);
    }

    fn take_deferred_speculative_releases(&mut self) -> Vec<usize> {
        let running_ids = self
            .running
            .iter()
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect::<HashSet<_>>();
        let mut released_ids = HashSet::new();
        std::mem::take(&mut self.preempted_sequence_ids)
            .into_iter()
            .filter(|seq_id| !running_ids.contains(seq_id) && released_ids.insert(*seq_id))
            .collect()
    }

    fn sort_running_by_priority_fcfs(&mut self) {
        self.running
            .make_contiguous()
            .sort_by_key(|seq| get_mut_arcmutex!(seq).timestamp());
    }
}

impl Scheduler for PagedAttentionScheduler {
    fn add_seq(&mut self, seq: Sequence) {
        self.waiting.push_back(Arc::new(Mutex::new(seq)));
    }
    fn cancel_closed_response_groups(&mut self) {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .for_each(|seq| {
                let mut seq = get_mut_arcmutex!(seq);
                seq.latch_cancellation();
                if seq.response_is_closed() && !seq.is_finished_paged_attn() {
                    seq.set_state(SequenceState::Done(StopReason::Canceled));
                }
            });
    }
    fn schedule(
        &mut self,
        logger: &IntervalLogger,
        prefix_validator: Option<&mut dyn PagedPrefixCacheValidator>,
    ) -> SchedulerOutput<'_> {
        let output = self.schedule(logger, prefix_validator);
        let preempted_sequence_ids = self.take_deferred_speculative_releases();
        SchedulerOutput::PagedAttention {
            output,
            preempted_sequence_ids,
        }
    }
    fn waiting_len(&self) -> usize {
        self.waiting.len()
    }
    fn running_len(&self) -> usize {
        self.running.len()
    }
    fn block_size(&self) -> Option<usize> {
        Some(self.block_size)
    }
    fn free_finished_sequence_groups(&mut self) {
        self.free_finished_sequence_groups()
    }
    fn get_finished_recurrent_slots(&self) -> Vec<(usize, usize)> {
        let mut slots = self.finished_recurrent_slots.clone();
        slots.extend(
            self.running
                .iter()
                .chain(self.waiting.iter())
                .filter_map(|seq| {
                    let seq = get_mut_arcmutex!(seq);
                    seq.is_finished_paged_attn()
                        .then(|| seq.recurrent_state_idx().map(|slot| (*seq.id(), slot)))
                        .flatten()
                }),
        );
        slots
    }
    fn finished_reply_prefixes(&self) -> Vec<(Vec<u32>, usize)> {
        let others_waiting = self
            .waiting
            .iter()
            .any(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());
        if !self.prefix_caching_enabled || others_waiting {
            return Vec::new();
        }
        self.running
            .iter()
            .chain(self.waiting.iter())
            .filter_map(|seq| {
                let seq = get_mut_arcmutex!(seq);
                let replied = matches!(
                    seq.getstate(),
                    SequenceState::Done(
                        StopReason::Eos
                            | StopReason::StopTok(_)
                            | StopReason::StopString { .. }
                            | StopReason::ToolCalls
                            | StopReason::Length(_)
                    )
                );
                let toks = seq.get_toks();
                let prompt = seq.prompt_tokens();
                // the reply has to carry the next snapshot past the prompt's last full block
                let past_prompt_snapshot = toks.len().saturating_sub(1) / self.block_size
                    > prompt.saturating_sub(1) / self.block_size;
                (replied
                    && past_prompt_snapshot
                    && !seq.is_prefix_warmup()
                    && !seq.return_raw_logits
                    && seq.mm_features().is_empty()
                    && seq.storable_states())
                .then(|| (toks.to_vec(), prompt))
            })
            .collect()
    }

    fn get_finished_sequence_ids(&self) -> Vec<usize> {
        self.running
            .iter()
            .chain(self.waiting.iter())
            .filter(|seq| get_mut_arcmutex!(seq).is_finished_paged_attn())
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect()
    }
    fn kv_cache_manager(&self) -> Option<Arc<tokio::sync::Mutex<KVCacheManager>>> {
        Some(self.kv_cache_manager.clone())
    }
    fn set_prefix_caching_enabled(&mut self, enabled: bool) {
        self.set_prefix_caching_enabled_sync(enabled);
    }
    fn set_requires_uniform_prompt_batch(&mut self, required: bool) {
        self.requires_uniform_prompt_batch = required;
    }
    fn set_requires_uniform_completion_batch(&mut self, required: bool) {
        self.requires_uniform_completion_batch = required;
    }
    fn set_requires_uniform_media_batch(&mut self, required: bool) {
        self.requires_uniform_media_batch = required;
    }
    fn set_supports_packed_prefill(&mut self, supported: bool) {
        self.supports_packed_prefill = supported;
    }
    fn set_prefill_has_per_sequence_state(&mut self, enabled: bool) {
        self.prefill_has_per_sequence_state = enabled;
    }
    fn set_scheduler_visible_prompt_chunks(
        &mut self,
        enabled: bool,
        require_block_alignment: bool,
        prefix_policy: SpeculativePrefixCheckpointPolicy,
    ) {
        self.scheduler_visible_prompt_chunks = enabled;
        self.prompt_chunks_require_block_alignment = require_block_alignment;
        self.prefix_policy = prefix_policy;
    }

    fn set_prompt_activations_admitted(&mut self, admitted: bool) {
        self.prompt_activations_admitted = admitted;
    }

    fn set_mixed_paged_steps(&mut self, enabled: bool) {
        self.mixed_paged_steps = enabled;
    }

    fn defer_prompt_tail(&mut self, first_omitted_sequence_id: usize) {
        self.next_prompt_sequence_id = Some(first_omitted_sequence_id);
    }

    fn set_waiting_prompt_preemption_enabled(&mut self, enabled: bool) {
        self.waiting_prompt_preemption_enabled = enabled;
    }

    fn can_continue_decode_batch(&self, sequence_ids: &[usize]) -> bool {
        self.can_continue_decode_batch_inner(
            sequence_ids,
            TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst),
        )
    }

    fn record_decode_continuation(&mut self) {
        let rows = self.live_completion_rows();
        let (_, next_cursor) = Self::completion_batch_indices(
            &rows,
            self.completion_cursor,
            self.config.max_num_batched_tokens,
        );
        self.completion_cursor = next_cursor;
        self.record_decode_step();
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod prefix_miss_tests {
    use super::{EVICTED, NOT_CACHED, PrefixLookup, prefix_miss_reason};

    const BLOCK: usize = 32;

    fn lookup(
        matched: usize,
        reused: usize,
        next_block_cause: Option<&'static str>,
    ) -> PrefixLookup {
        PrefixLookup {
            seq_id: 0,
            prompt_tokens: 10 * BLOCK + 1,
            matched,
            reused,
            block_size: BLOCK,
            next_block_cause,
            validation: Some(("checkpoint_unavailable", Some("snapshot_reclaimed"))),
        }
    }

    #[test]
    fn a_full_reuse_is_no_miss_and_a_never_cached_tail_is_not_an_eviction() {
        assert_eq!(
            prefix_miss_reason(&lookup(10 * BLOCK, 10 * BLOCK, None)),
            None
        );
        assert_eq!(
            prefix_miss_reason(&lookup(6 * BLOCK, 6 * BLOCK, None)),
            Some((NOT_CACHED, None))
        );
    }

    #[test]
    fn an_evicted_block_names_its_cause_and_a_validation_cut_wins() {
        assert_eq!(
            prefix_miss_reason(&lookup(6 * BLOCK, 6 * BLOCK, Some("block_pressure"))),
            Some((EVICTED, Some("block_pressure")))
        );
        assert_eq!(
            prefix_miss_reason(&lookup(10 * BLOCK, 0, None)),
            Some(("checkpoint_unavailable", Some("snapshot_reclaimed")))
        );
    }
}
