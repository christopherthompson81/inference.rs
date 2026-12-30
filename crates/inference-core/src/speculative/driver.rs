use crate::speculative::DraftSequence;
use futures::future::BoxFuture;
use std::sync::Arc;

use inference_tensor::{Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::IntervalLogger;
use crate::pipeline::Pipeline;
use crate::pipeline::sampling::{
    cache_finished_sequence, finish_or_add_toks_to_seq, sample_sequence,
};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::{Sequence, SequenceRecognizer, SequenceState};

use super::autotuner::{DraftOutcome, SpeculativeAutotuner};
use super::cache::{SpeculativeCacheAccess, SpeculativeCacheGuard, SpeculativeCacheOutcome};
#[cfg(feature = "cuda")]
use super::proposer::SpeculativeProposePrepareCtx;
use super::proposer::{
    SpeculativeCommitRow, SpeculativeFollowCtx, SpeculativeProposalBatch,
    SpeculativeProposalDistribution, SpeculativeProposeBatchCtx, SpeculativeProposePreparation,
    SpeculativeTokens,
};
use super::staging::{StagedBatchState, staged_batch_state};
use super::verifier::{
    DeviceVerification, TreeVerification, VerificationInput, VerificationOutcome,
    finish_verified_step, finish_verified_tree_step, vulkan_greedy_verify_batch,
};
#[cfg(feature = "cuda")]
use super::verifier::{
    GreedyDeviceVerifyInput, SparseRejectionVerifyInput,
    complete_sparse_rejection_device_verify_batch, greedy_device_verify_batch,
    sparse_rejection_device_verify_batch, try_submit_sparse_rejection_device_verify_batch,
};
use super::{SpeculativeBatchObservation, SpeculativeBatchPlan};

// draft tokens a grammar forced, which verification takes whatever the drafter proposed there
const FORCED_DRAFTS_METRIC: &str = "inference_speculative_grammar_forced_drafts_total";
// verify steps whose drafts formed trees
const TREE_STEPS_METRIC: &str = "inference_speculative_tree_steps_total";

struct PreparedVerification {
    base_len: usize,
    proposal: SpeculativeTokens,
    proposal_distribution: Option<SpeculativeProposalDistribution>,
    tree_parents: Option<Vec<i32>>,
}

#[cfg(any(feature = "cuda", test))]
fn materialize_prepared_proposals(prepared: &mut [Option<PreparedVerification>]) -> Result<()> {
    let device_rows = prepared
        .iter()
        .enumerate()
        .filter_map(|(idx, prepared)| {
            prepared
                .as_ref()?
                .proposal
                .as_device()
                // a Vulkan row's drafts come back with its verify tokens
                .filter(|tokens| !tokens.device().is_vulkan())
                .map(|tokens| (idx, tokens.clone()))
        })
        .collect::<Vec<_>>();
    if device_rows.is_empty() {
        return Ok(());
    }
    let device = device_rows[0].1.device();
    if device_rows
        .iter()
        .any(|(_, tokens)| !tokens.device().same_device(device))
    {
        inference_tensor::bail!("one speculative verification batch cannot span devices");
    }
    let tensors = device_rows
        .iter()
        .map(|(_, tokens)| tokens)
        .collect::<Vec<_>>();
    let rows = Tensor::stack(&tensors, 0)?.to_vec2::<u32>()?;
    for ((idx, _), tokens) in device_rows.into_iter().zip(rows) {
        prepared[idx]
            .as_mut()
            .expect("device proposal row disappeared")
            .proposal = SpeculativeTokens::Host(tokens);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", test))]
fn complete_after_preparation<T, U>(
    preparation: Result<T>,
    complete: impl FnOnce() -> Result<U>,
) -> Result<(T, U)> {
    let completion = complete();
    match preparation {
        Ok(preparation) => Ok((preparation, completion?)),
        Err(error) => Err(error),
    }
}

fn commit_then_publish_verified_batch<T: ?Sized>(
    target: &mut T,
    commit: impl FnOnce(&mut T) -> Result<()>,
    publish: impl FnOnce(&mut T) -> Result<()>,
) -> Result<()> {
    commit(target)?;
    publish(target)
}

/// A pipeline whose model takes speculative decoding; the proposer steps go straight to that model.
pub trait SpeculativePipelineExt: Pipeline {
    fn speculative_target(&self) -> &dyn inference_nn::speculative::SpeculativeTargetMixin;

    fn speculative_target_mut(
        &mut self,
    ) -> &mut dyn inference_nn::speculative::SpeculativeTargetMixin;

    fn has_speculative_proposer(&self) -> bool {
        self.speculative_target().has_speculative_proposer()
    }

    fn speculative_plan(&self, batch_size: usize) -> Option<SpeculativeBatchPlan> {
        self.speculative_target().speculative_plan(batch_size)
    }

    /// How far below the target's top logit greedy verification still accepts a draft, in nats.
    fn speculative_greedy_tolerance(&self) -> f32 {
        0.0
    }

    fn speculative_observe(&self, observation: SpeculativeBatchObservation) {
        self.speculative_target().speculative_observe(observation);
    }

    fn speculative_bypass(&mut self, seq_ids: &[usize]) -> Result<()> {
        self.speculative_target_mut().speculative_bypass(seq_ids)
    }

    fn speculative_follow(&mut self, ctx: SpeculativeFollowCtx<'_>) -> Result<bool> {
        self.speculative_target_mut().speculative_follow(ctx)
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        self.speculative_target().speculative_target_hiddens(rows)
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let _forward = inference_tensor::cpu_fallback::ForwardScope::enter();
        self.speculative_target_mut().speculative_propose(ctx)
    }

    #[cfg(feature = "cuda")]
    fn speculative_prepare_propose(
        &mut self,
        ctx: SpeculativeProposePrepareCtx<'_>,
    ) -> Result<Option<Box<dyn SpeculativeProposePreparation>>> {
        self.speculative_target_mut()
            .speculative_prepare_propose(ctx)
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        self.speculative_target_mut().speculative_commit(rows)
    }

    fn speculative_tree_commit(
        &mut self,
        paths: &[(usize, Vec<usize>)],
        defer: bool,
    ) -> Result<()> {
        self.speculative_target_mut()
            .speculative_tree_commit(paths, defer)
    }

    fn speculative_tree_flush(&mut self) -> Result<()> {
        self.speculative_target_mut().speculative_tree_flush()
    }

    #[cfg(feature = "cuda")]
    fn cuda_sparse_rejection_workspace(
        &self,
    ) -> &std::sync::Mutex<Option<crate::speculative::CudaSparseRejectionWorkspace>>;

    fn speculative_autotuner(&self) -> &std::sync::Mutex<SpeculativeAutotuner>;
}

/// The model's plan for a step proposing for `seq_ids`, at the depth the autotuner picks when its proposer has
/// several to choose from.
fn plan_speculative_step(
    target: &dyn SpeculativePipelineExt,
    seq_ids: &[usize],
) -> Option<SpeculativeBatchPlan> {
    let mut plan = target.speculative_plan(seq_ids.len())?;
    let candidates = target.speculative_target().speculative_depth_candidates();
    let mut tuner = target
        .speculative_autotuner()
        .lock()
        .expect("speculative autotuner poisoned");
    tuner.set_candidates(&candidates);
    tuner.end_plain_step(seq_ids, std::time::Instant::now());
    if tuner.is_active() && plan.proposal_len > 0 {
        plan.proposal_len = tuner.choose(seq_ids, plan.proposal_len);
    }
    Some(plan)
}

/// Drop staged speculative proposals when the next step cannot verify them.
///
/// Staged tokens are only valid for the immediately following speculative
/// verification forward pass. If batching, cache backend choice, or another
/// constraint makes specdec unavailable for that pass, keeping them would let a
/// later step verify tokens against the wrong target state.
pub(crate) fn clear_staged_speculative_tokens(seqs: &mut [&mut Sequence]) {
    for seq in seqs.iter_mut() {
        if seq.active_staged_speculative_len() > 0 {
            metrics::counter!("inference_speculative_staged_drops_total").increment(1);
        }
        seq.clear_staged_speculative_tokens();
    }
}

// Boxed so the pipeline wrappers that await it stay small; see `sample_and_add_toks`.
#[allow(clippy::too_many_arguments)]
pub fn try_sample_speculative_causal_gen<'a, C>(
    target: &'a mut dyn SpeculativePipelineExt,
    seqs: &'a mut [&mut Sequence],
    logits: &'a [Tensor],
    batched_logits: Option<&'a Tensor>,
    prefix_cacher: &'a mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &'a C,
    logger: &'a IntervalLogger,
) -> BoxFuture<'a, Result<bool>>
where
    C: SpeculativeCacheAccess + Sync,
    C::Guard: Send,
{
    Box::pin(try_sample_speculative_causal_gen_impl(
        target,
        seqs,
        logits,
        batched_logits,
        prefix_cacher,
        disable_eos_stop,
        rng,
        cache,
        logger,
    ))
}

#[allow(clippy::too_many_arguments)]
async fn try_sample_speculative_causal_gen_impl<C>(
    target: &mut dyn SpeculativePipelineExt,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    batched_logits: Option<&Tensor>,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    logger: &IntervalLogger,
) -> Result<bool>
where
    C: SpeculativeCacheAccess + Sync,
    C::Guard: Send,
{
    #[cfg(not(feature = "cuda"))]
    let _ = batched_logits;

    if !target.has_speculative_proposer() || seqs.is_empty() || logits.len() != seqs.len() {
        clear_staged_speculative_tokens(seqs);
        return Ok(false);
    }

    let staged_state = staged_batch_state(seqs);
    match staged_state {
        StagedBatchState::Homogeneous(staged_len) => {
            verify_staged_batch(
                target,
                seqs,
                logits,
                batched_logits,
                staged_len,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                logger,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::Mixed => {
            trim_mixed_staged_allocations(seqs, cache)?;
            clear_staged_speculative_tokens(seqs);
            let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
            let Some(plan) = plan_speculative_step(target, &seq_ids) else {
                return Ok(false);
            };
            if plan.proposal_len == 0 {
                mark_batch_bypassed(target, seqs)?;
                return Ok(false);
            }
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                plan,
            )
            .await?;
            Ok(true)
        }
        StagedBatchState::None => {
            let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
            let Some(plan) = plan_speculative_step(target, &seq_ids) else {
                return Ok(false);
            };
            if plan.proposal_len == 0 {
                let base_lens = seqs
                    .iter()
                    .map(|seq| seq.get_toks().len())
                    .collect::<Vec<_>>();
                let rows = (0..seqs.len()).map(|idx| (idx, 1)).collect::<Vec<_>>();
                let sequences = seqs.iter().map(|seq| &**seq).collect::<Vec<_>>();
                follow_or_bypass(target, &seq_ids, &base_lens, &rows, cache, &sequences)?;
                return Ok(false);
            }
            bootstrap_staged_batch(
                target,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                cache,
                plan,
            )
            .await?;
            Ok(true)
        }
    }
}

fn trim_mixed_staged_allocations<C>(seqs: &mut [&mut Sequence], cache: &C) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    for seq in seqs.iter_mut() {
        let staged_len = seq.active_staged_speculative_len();
        if staged_len == 0 {
            continue;
        }
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            continue;
        };
        let mut guard = cache.guard_for_reserved(*seq.id(), base_len, staged_len + 1);
        guard.rollback_to(seq.get_toks().len())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn bootstrap_staged_batch<C>(
    target: &mut dyn SpeculativePipelineExt,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    plan: SpeculativeBatchPlan,
) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    let general_metadata = target.get_metadata();
    let use_async_pool = seqs.len() > 1;

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();

    for (idx, (seq, logits)) in seqs.iter_mut().zip(logits.iter()).enumerate() {
        let base_len = seq.get_toks().len();
        let return_logprobs = seq.return_logprobs();
        let eos_tok = seq.effective_eos_tokens(&general_metadata.eos_tok, disable_eos_stop);
        let anchor = sample_sequence(
            logits.clone(),
            seq,
            return_logprobs,
            eos_tok,
            general_metadata.llg_factory.clone(),
            general_metadata.max_seq_len,
            rng.clone(),
            use_async_pool,
            false,
            use_async_pool,
        )
        .await?;
        let sampled_token = anchor.token;
        finish_or_add_toks_to_seq(target, prefix_cacher, seq, anchor, eos_tok, true).await?;
        if !matches!(seq.getstate(), SequenceState::Done(_)) {
            active_indices.push(idx);
            sampled_tokens.push(sampled_token);
            base_lens.push(base_len);
            hidden_rows.push((idx, 0));
        }
    }

    propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
        None,
        Some(plan),
    )
}

#[allow(clippy::too_many_arguments)]
async fn verify_staged_batch<C>(
    target: &mut dyn SpeculativePipelineExt,
    seqs: &mut [&mut Sequence],
    logits: &[Tensor],
    batched_logits: Option<&Tensor>,
    staged_len: usize,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    logger: &IntervalLogger,
) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    #[cfg(not(feature = "cuda"))]
    let _ = batched_logits;
    #[cfg(feature = "cuda")]
    let mut proposer_preparation: Option<Box<dyn SpeculativeProposePreparation>> = None;
    #[cfg(not(feature = "cuda"))]
    let proposer_preparation: Option<Box<dyn SpeculativeProposePreparation>> = None;

    let mut prepared = Vec::with_capacity(seqs.len());
    let mut cache_guards: Vec<Option<C::Guard>> = Vec::with_capacity(seqs.len());
    for seq in seqs.iter_mut() {
        let Some(base_len) = seq.get_toks().len().checked_sub(1) else {
            cache_guards.push(None);
            prepared.push(None);
            continue;
        };
        let tree_parents = seq.take_staged_speculative_tree();
        let proposal = seq.take_staged_speculative_tokens();
        let proposal_distribution = seq.take_staged_speculative_distribution();
        if proposal.len() != staged_len {
            if !proposal.is_empty() {
                metrics::counter!("inference_speculative_staged_drops_total").increment(1);
            }
            seq.clear_staged_speculative_tokens();
            cache_guards.push(None);
            prepared.push(None);
            continue;
        }

        cache_guards.push(Some(cache.guard_for_reserved(
            *seq.id(),
            base_len,
            staged_len + 1,
        )));
        prepared.push(Some(PreparedVerification {
            base_len,
            proposal,
            proposal_distribution,
            tree_parents,
        }));
    }

    // a tree step samples its rows on the host as it walks the tree
    let tree_step = prepared
        .iter()
        .flatten()
        .any(|prepared| prepared.tree_parents.is_some());
    if tree_step {
        metrics::counter!(TREE_STEPS_METRIC).increment(1);
    }
    #[cfg(feature = "cuda")]
    let mut device_verifications = if tree_step {
        std::iter::repeat_with(|| None).take(seqs.len()).collect()
    } else {
        let active_indices = prepared
            .iter()
            .enumerate()
            .filter_map(|(idx, prepared)| prepared.as_ref().map(|_| idx))
            .collect::<Vec<_>>();
        let inputs = active_indices
            .iter()
            .map(|&idx| GreedyDeviceVerifyInput {
                seq: seqs[idx],
                logits: &logits[idx],
            })
            .collect::<Vec<_>>();
        let verified = greedy_device_verify_batch(&inputs)?;
        let mut aligned = std::iter::repeat_with(|| None)
            .take(seqs.len())
            .collect::<Vec<_>>();
        for (idx, tokens) in active_indices.iter().copied().zip(verified) {
            aligned[idx] = tokens.map(DeviceVerification::TargetTokens);
        }
        let mut sparse_indices = Vec::new();
        let mut sparse_inputs = Vec::new();
        for &idx in &active_indices {
            if aligned[idx].is_some() {
                continue;
            }
            let Some(prepared) = prepared[idx].as_ref() else {
                continue;
            };
            sparse_indices.push(idx);
            sparse_inputs.push(SparseRejectionVerifyInput {
                seq: seqs[idx],
                logits: &logits[idx],
                proposal: &prepared.proposal,
                distribution: prepared.proposal_distribution.as_ref(),
            });
        }
        let batched_target_logits = batched_logits.filter(|_| {
            sparse_indices.len() == seqs.len() && sparse_indices.iter().copied().eq(0..seqs.len())
        });
        let pending_sparse = {
            let mut workspace = target
                .cuda_sparse_rejection_workspace()
                .lock()
                .expect("CUDA sparse rejection workspace mutex poisoned");
            try_submit_sparse_rejection_device_verify_batch(
                &sparse_inputs,
                batched_target_logits,
                &rng,
                &mut workspace,
            )?
        };
        let sparse_output = if let Some(pending_sparse) = pending_sparse {
            drop(sparse_inputs);
            let preparation = if sparse_indices.len() == active_indices.len()
                && sparse_indices.iter().eq(active_indices.iter())
                && active_indices.len() == seqs.len()
                && active_indices.iter().copied().eq(0..seqs.len())
            {
                let seq_ids = active_indices
                    .iter()
                    .map(|idx| *seqs[*idx].id())
                    .collect::<Vec<_>>();
                let base_lens = active_indices
                    .iter()
                    .map(|idx| {
                        prepared[*idx]
                            .as_ref()
                            .expect("active speculative row disappeared")
                            .base_len
                    })
                    .collect::<Vec<_>>();
                let target_rows = active_indices
                    .iter()
                    .map(|idx| (*idx, staged_len + 1))
                    .collect::<Vec<_>>();
                target.speculative_prepare_propose(SpeculativeProposePrepareCtx {
                    seq_ids: &seq_ids,
                    base_lens: &base_lens,
                    target_rows: &target_rows,
                })
            } else {
                Ok(None)
            };
            let (preparation, output) = complete_after_preparation(preparation, || {
                let mut workspace = target
                    .cuda_sparse_rejection_workspace()
                    .lock()
                    .expect("CUDA sparse rejection workspace mutex poisoned");
                complete_sparse_rejection_device_verify_batch(pending_sparse, &mut workspace)
            })?;
            proposer_preparation = preparation;
            output
        } else {
            let output = {
                let mut workspace = target
                    .cuda_sparse_rejection_workspace()
                    .lock()
                    .expect("CUDA sparse rejection workspace mutex poisoned");
                sparse_rejection_device_verify_batch(
                    &sparse_inputs,
                    batched_target_logits,
                    &rng,
                    &mut workspace,
                )?
            };
            drop(sparse_inputs);
            output
        };
        for ((idx, verification), proposal) in sparse_indices
            .into_iter()
            .zip(sparse_output.verifications)
            .zip(sparse_output.materialized_proposals)
        {
            aligned[idx] = verification;
            if let Some(proposal) = proposal {
                prepared[idx]
                    .as_mut()
                    .expect("sparse proposal disappeared during verification")
                    .proposal = SpeculativeTokens::Host(proposal);
            }
        }
        materialize_prepared_proposals(&mut prepared)?;
        aligned
    };
    #[cfg(not(feature = "cuda"))]
    let mut device_verifications = std::iter::repeat_with(|| None)
        .take(seqs.len())
        .collect::<Vec<Option<DeviceVerification>>>();
    // Vulkan's greedy rows: their argmax on the device, every row and its drafts read back in one transfer
    let pending = device_verifications
        .iter()
        .zip(&prepared)
        .map(|(done, prepared)| match (done, prepared) {
            (None, Some(prepared)) if !tree_step => Some(prepared.proposal.as_device()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if pending.iter().any(Option::is_some) {
        let verified = vulkan_greedy_verify_batch(seqs, logits, &pending)?;
        for (idx, verified) in verified.into_iter().enumerate() {
            let Some(verified) = verified else {
                continue;
            };
            if let Some(drafts) = verified.drafts {
                prepared[idx]
                    .as_mut()
                    .expect("a verified row has a proposal")
                    .proposal = SpeculativeTokens::Host(drafts);
            }
            device_verifications[idx] = Some(DeviceVerification::TargetTokens(verified.targets));
        }
    }

    let mut outcomes: Vec<Option<VerificationOutcome>> = Vec::with_capacity(seqs.len());
    let mut cache_outcomes: Vec<Option<SpeculativeCacheOutcome>> = Vec::with_capacity(seqs.len());
    let mut tree_paths = Vec::new();
    for (idx, (seq, logits)) in seqs.iter_mut().zip(logits.iter()).enumerate() {
        let Some(prepared) = prepared[idx].take() else {
            cache_outcomes.push(None);
            outcomes.push(None);
            continue;
        };
        if tree_step {
            let tokens = prepared.proposal.into_vec()?;
            let parents = prepared
                .tree_parents
                .unwrap_or_else(|| inference_nn::speculative::chain_parents(tokens.len()));
            let tree = inference_nn::speculative::SpeculativeTree { tokens, parents };
            let (outcome, path) = finish_verified_tree_step(
                target,
                seq,
                TreeVerification {
                    verify_logits: logits.clone(),
                    tree: &tree,
                    base_len: prepared.base_len,
                },
                prefix_cacher,
                disable_eos_stop,
                rng.clone(),
            )
            .await?;
            cache_outcomes.push(Some(SpeculativeCacheOutcome {
                keep_len: outcome.keep_len,
                accepted_all: outcome.accepted_drafts == outcome.proposed_drafts,
            }));
            tree_paths.push((idx, path));
            outcomes.push(Some(outcome));
            continue;
        }
        let outcome = finish_verified_step(
            target,
            seq,
            VerificationInput {
                verify_logits: logits.clone(),
                proposal: prepared.proposal.into_vec()?,
                proposal_distribution: prepared.proposal_distribution,
                base_len: prepared.base_len,
                anchor_to_emit: None,
                device_verification: device_verifications[idx].take(),
                greedy_tolerance: target.speculative_greedy_tolerance(),
            },
            prefix_cacher,
            disable_eos_stop,
            rng.clone(),
        )
        .await?;
        let accepted_all = outcome.accepted_drafts == outcome.proposed_drafts;
        cache_outcomes.push(Some(SpeculativeCacheOutcome {
            keep_len: outcome.keep_len,
            accepted_all,
        }));
        outcomes.push(Some(outcome));
    }
    cache.finish_verification_batch(&mut cache_guards, seqs, &cache_outcomes)?;
    let commit_rows = outcomes
        .iter()
        .enumerate()
        .filter_map(|(batch_idx, outcome)| {
            outcome.as_ref().map(|outcome| SpeculativeCommitRow {
                seq_id: *seqs[batch_idx].id(),
                batch_idx,
                keep_rows: outcome.accepted_drafts + 1,
                accepted_all: outcome.accepted_drafts == outcome.proposed_drafts,
                terminal: matches!(seqs[batch_idx].getstate(), SequenceState::Done(_)),
            })
        })
        .collect::<Vec<_>>();
    commit_then_publish_verified_batch(
        target,
        |target| {
            if tree_step {
                // a sequence that finished applies its state now, so only an all-live step defers
                let defer = commit_rows.iter().all(|row| !row.terminal);
                target.speculative_tree_commit(&tree_paths, defer)?;
            }
            target.speculative_commit(&commit_rows)
        },
        |target| {
            for (seq, outcome) in seqs.iter_mut().zip(outcomes.iter()) {
                if let Some(outcome) = outcome {
                    seq.set_num_computed_tokens(outcome.keep_len);
                    if matches!(seq.getstate(), SequenceState::Done(_)) {
                        cache_finished_sequence(target, prefix_cacher, seq)?;
                    }
                }
            }
            Ok(())
        },
    )?;

    let mut active_indices = Vec::new();
    let mut sampled_tokens = Vec::new();
    let mut base_lens = Vec::new();
    let mut hidden_rows = Vec::new();
    let mut num_drafts = 0usize;
    let mut num_draft_tokens = 0usize;
    let mut num_accepted_tokens = 0usize;
    let mut max_proposed = 0usize;
    for outcome in outcomes.iter().flatten() {
        num_drafts += 1;
        num_draft_tokens += outcome.proposed_drafts;
        num_accepted_tokens += outcome.accepted_drafts;
        max_proposed = max_proposed.max(outcome.proposed_drafts);
    }
    let mut accepted_per_pos = vec![0usize; max_proposed];
    for outcome in outcomes.iter().flatten() {
        for count in accepted_per_pos.iter_mut().take(outcome.accepted_drafts) {
            *count += 1;
        }
    }
    logger.add_speculative_stats(
        num_drafts,
        num_draft_tokens,
        num_accepted_tokens,
        &accepted_per_pos,
    );
    for (seq, outcome) in seqs.iter_mut().zip(outcomes.iter()) {
        if let Some(outcome) = outcome {
            seq.record_drafts(outcome.proposed_drafts, outcome.accepted_drafts);
        }
    }
    {
        let mut tuner = autotuner(target);
        if tuner.is_active() {
            let observed = outcomes
                .iter()
                .enumerate()
                .filter_map(|(idx, outcome)| {
                    outcome.as_ref().map(|outcome| DraftOutcome {
                        seq_id: *seqs[idx].id(),
                        proposed: outcome.proposed_drafts,
                        accepted: outcome.accepted_drafts,
                    })
                })
                .collect::<Vec<_>>();
            tuner.record_verification(std::time::Instant::now(), &observed);
            let finished = outcomes
                .iter()
                .enumerate()
                .filter(|(_, outcome)| {
                    outcome
                        .as_ref()
                        .is_some_and(|outcome| outcome.continuation_token.is_none())
                })
                .map(|(idx, _)| *seqs[idx].id())
                .collect::<Vec<_>>();
            tuner.release(&finished);
        }
    }
    if num_drafts > 0 {
        target.speculative_observe(SpeculativeBatchObservation {
            batch_size: seqs.len(),
            proposal_len: staged_len,
            accepted_drafts: num_accepted_tokens,
            sequences: num_drafts,
            proposed_drafts: num_draft_tokens,
        });
    }
    for (idx, outcome) in outcomes.iter().enumerate() {
        let Some(outcome) = outcome else {
            continue;
        };
        let Some(continuation_token) = outcome.continuation_token else {
            continue;
        };
        active_indices.push(idx);
        sampled_tokens.push(continuation_token);
        base_lens.push(outcome.keep_len);
        hidden_rows.push((idx, outcome.accepted_drafts));
    }

    let staged = propose_and_stage_batch(
        target,
        seqs,
        &active_indices,
        &sampled_tokens,
        &base_lens,
        &hidden_rows,
        rng,
        cache,
        proposer_preparation.as_deref(),
        None,
    );
    if tree_step {
        target.speculative_tree_flush()?;
    }
    staged
}

#[allow(clippy::too_many_arguments)]
fn propose_and_stage_batch<C>(
    target: &mut dyn SpeculativePipelineExt,
    seqs: &mut [&mut Sequence],
    active_indices: &[usize],
    sampled_tokens: &[u32],
    base_lens: &[usize],
    hidden_rows: &[(usize, usize)],
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    cache: &C,
    preparation: Option<&dyn SpeculativeProposePreparation>,
    plan: Option<SpeculativeBatchPlan>,
) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    // Staging in one concrete sequence:
    //
    //   1. Target verifies [A B C D E F G].
    //   2. Drafts B..G are accepted, then the verifier samples continuation H
    //      from the last verified row. The cache contains A..G, but not H.
    //   3. We still have the target hidden state for G, and we just sampled H,
    //      so the proposer can immediately draft [I J K L M N].
    //   4. Store [I J K L M N] on the sequence. The next target decode
    //      forward consumes [H I J K L M N], appending H and verifying the
    //      staged tokens in one pass.
    //
    // In a batch, every participating sequence follows the same shape with the
    // same proposal width. Acceptance can still differ per sequence; only the
    // target forward shape is fixed.
    if active_indices.is_empty() {
        return Ok(());
    }
    let seq_ids = active_indices
        .iter()
        .map(|idx| *seqs[*idx].id())
        .collect::<Vec<_>>();
    let Some(plan) = plan.or_else(|| plan_speculative_step(target, &seq_ids)) else {
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    let proposal_len = plan.proposal_len;
    if proposal_len == 0 {
        clear_active_staged(seqs, active_indices);
        let target_rows = hidden_rows
            .iter()
            .map(|(batch_idx, accepted)| (*batch_idx, accepted + 1))
            .collect::<Vec<_>>();
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx])
            .collect::<Vec<_>>();
        return follow_or_bypass(target, &seq_ids, base_lens, &target_rows, cache, &sequences);
    }

    let can_stage = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        cache.can_stage_proposal(&sequences, base_lens, proposal_len)
    };
    if !can_stage {
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    }

    // a grammar forcing every draft leaves the drafter nothing to guess: it only takes the context, as on a plain step
    if let Some(forced) = fully_forced_drafts(seqs, active_indices, proposal_len) {
        let target_rows = hidden_rows
            .iter()
            .map(|(batch_idx, accepted)| (*batch_idx, accepted + 1))
            .collect::<Vec<_>>();
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx])
            .collect::<Vec<_>>();
        follow_or_bypass(target, &seq_ids, base_lens, &target_rows, cache, &sequences)?;
        autotuner(target).cancel_step();
        for (idx, tokens) in active_indices.iter().zip(forced) {
            metrics::counter!(FORCED_DRAFTS_METRIC).increment(tokens.len() as u64);
            seqs[*idx].set_staged_speculative(tokens, None);
        }
        return Ok(());
    }

    let target_hiddens = if plan.needs_target_hiddens {
        match target.speculative_target_hiddens(hidden_rows)? {
            Some(hidden) => Some(hidden),
            None => {
                target.speculative_bypass(&seq_ids)?;
                clear_active_staged(seqs, active_indices);
                return Ok(());
            }
        }
    } else {
        None
    };

    let proposal_batch = {
        let sequences = active_indices
            .iter()
            .map(|idx| &*seqs[*idx] as &Sequence)
            .collect::<Vec<_>>();
        let draft_sequences = sequences
            .iter()
            .map(|seq| *seq as &dyn DraftSequence)
            .collect::<Vec<_>>();
        let target_rows = hidden_rows
            .iter()
            .map(|(batch_idx, accepted)| (*batch_idx, accepted + 1))
            .collect::<Vec<_>>();
        autotuner(target).begin_step(&seq_ids, proposal_len, std::time::Instant::now());
        target.speculative_propose(SpeculativeProposeBatchCtx {
            proposal_len,
            sampled_tokens,
            sampled_tokens_emitted: true,
            seq_ids: &seq_ids,
            base_lens,
            sequences: &draft_sequences,
            cache: cache.proposer_cache(&sequences)?,
            target_hiddens,
            target_rows: &target_rows,
            preparation,
            rng: rng.clone(),
        })?
    };

    let Some(proposal_batch) = proposal_batch else {
        autotuner(target).cancel_step();
        target.speculative_bypass(&seq_ids)?;
        clear_active_staged(seqs, active_indices);
        return Ok(());
    };
    if proposal_batch.proposals.len() != active_indices.len() {
        inference_tensor::bail!(
            "speculative proposer returned {} proposals for {} active sequences",
            proposal_batch.proposals.len(),
            active_indices.len()
        );
    }

    let mut bypassed = Vec::new();
    for (idx, proposal) in active_indices.iter().zip(proposal_batch.proposals) {
        if let Some(parents) = proposal.tree_parents
            && proposal.tokens.len() == proposal_len
        {
            seqs[*idx].set_staged_speculative_tree(inference_nn::speculative::SpeculativeTree {
                tokens: proposal.tokens.into_vec()?,
                parents,
            });
        } else if proposal.tokens.len() == proposal_len {
            let tokens = with_forced_tokens(seqs[*idx], proposal.tokens)?;
            seqs[*idx].set_staged_speculative(tokens, proposal.distribution);
        } else {
            bypassed.push(*seqs[*idx].id());
            seqs[*idx].clear_staged_speculative_tokens();
        }
    }
    if !bypassed.is_empty() {
        autotuner(target).cancel_step();
        target.speculative_bypass(&bypassed)?;
    }

    Ok(())
}

/// The drafts with their leading tokens replaced by those the sequence's grammar forces next: under the grammar's
/// mask only they can be sampled there, so the verify step takes them all however the drafter guessed.
fn with_forced_tokens(seq: &mut Sequence, tokens: SpeculativeTokens) -> Result<SpeculativeTokens> {
    let SequenceRecognizer::Llguidance(matcher) = &mut seq.recognizer else {
        return Ok(tokens);
    };
    if matcher.is_stopped() {
        return Ok(tokens);
    }
    let forced = matcher.compute_ff_tokens();
    if forced.is_empty() {
        return Ok(tokens);
    }
    let mut tokens = tokens.into_vec()?;
    let forced_len = forced.len().min(tokens.len());
    tokens[..forced_len].copy_from_slice(&forced[..forced_len]);
    metrics::counter!(FORCED_DRAFTS_METRIC).increment(forced_len as u64);
    Ok(tokens.into())
}

/// Each active sequence's next `len` tokens, when its grammar forces at least that many.
fn fully_forced_drafts(
    seqs: &mut [&mut Sequence],
    active_indices: &[usize],
    len: usize,
) -> Option<Vec<Vec<u32>>> {
    active_indices
        .iter()
        .map(|idx| {
            let SequenceRecognizer::Llguidance(matcher) = &mut seqs[*idx].recognizer else {
                return None;
            };
            if matcher.is_stopped() {
                return None;
            }
            let forced = matcher.compute_ff_tokens();
            (forced.len() >= len).then(|| forced[..len].to_vec())
        })
        .collect()
}

fn autotuner(
    target: &dyn SpeculativePipelineExt,
) -> std::sync::MutexGuard<'_, SpeculativeAutotuner> {
    target
        .speculative_autotuner()
        .lock()
        .expect("speculative autotuner poisoned")
}

/// A step that drafts nothing: the proposer keeps the sequences ready to draft again where it can (the step timed
/// as a plain one), and bypasses them otherwise.
fn follow_or_bypass<C>(
    target: &mut dyn SpeculativePipelineExt,
    seq_ids: &[usize],
    base_lens: &[usize],
    target_rows: &[(usize, usize)],
    cache: &C,
    sequences: &[&Sequence],
) -> Result<()>
where
    C: SpeculativeCacheAccess,
{
    let followed = target.speculative_follow(SpeculativeFollowCtx {
        seq_ids,
        base_lens,
        target_rows,
        cache: cache.proposer_cache(sequences)?,
    })?;
    if followed {
        autotuner(target).begin_step(seq_ids, 0, std::time::Instant::now());
        Ok(())
    } else {
        target.speculative_bypass(seq_ids)
    }
}

fn mark_batch_bypassed(
    target: &mut dyn SpeculativePipelineExt,
    seqs: &[&mut Sequence],
) -> Result<()> {
    let seq_ids = seqs.iter().map(|seq| *seq.id()).collect::<Vec<_>>();
    target.speculative_bypass(&seq_ids)
}

fn clear_active_staged(seqs: &mut [&mut Sequence], active_indices: &[usize]) {
    for idx in active_indices {
        seqs[*idx].clear_staged_speculative_tokens();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use inference_tensor::{Device, Tensor};

    use super::{
        PreparedVerification, commit_then_publish_verified_batch, complete_after_preparation,
        materialize_prepared_proposals,
    };
    use crate::speculative::SpeculativeTokens;

    #[test]
    fn materializes_device_proposals_as_one_batch() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let mut prepared = vec![
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::from_device(Tensor::new(&[1u32, 2], &device)?)?,
                proposal_distribution: None,
                tree_parents: None,
            }),
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::Host(vec![3, 4]),
                proposal_distribution: None,
                tree_parents: None,
            }),
            Some(PreparedVerification {
                base_len: 0,
                proposal: SpeculativeTokens::from_device(Tensor::new(&[5u32, 6], &device)?)?,
                proposal_distribution: None,
                tree_parents: None,
            }),
        ];
        materialize_prepared_proposals(&mut prepared)?;
        let rows = prepared
            .iter()
            .map(|prepared| {
                prepared
                    .as_ref()
                    .expect("prepared row")
                    .proposal
                    .as_host()
                    .expect("host proposal")
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, [&[1, 2][..], &[3, 4][..], &[5, 6][..]]);
        Ok(())
    }

    #[test]
    fn completion_runs_after_preparation_error() {
        let completed = Cell::new(false);
        let preparation = Err::<(), _>(inference_tensor::Error::msg("preparation failed"));
        let error = complete_after_preparation(preparation, || {
            completed.set(true);
            Ok(())
        })
        .expect_err("preparation must remain the primary error");
        assert!(completed.get());
        assert!(error.to_string().contains("preparation failed"));
    }

    #[test]
    fn recurrent_commit_precedes_finished_prefix_publication() -> inference_tensor::Result<()> {
        let events = std::cell::RefCell::new(Vec::new());
        commit_then_publish_verified_batch(
            &mut (),
            |_| {
                events.borrow_mut().push("commit");
                Ok(())
            },
            |_| {
                assert_eq!(*events.borrow(), vec!["commit"]);
                events.borrow_mut().push("publish");
                Ok(())
            },
        )?;
        assert_eq!(events.into_inner(), vec!["commit", "publish"]);
        Ok(())
    }
}
