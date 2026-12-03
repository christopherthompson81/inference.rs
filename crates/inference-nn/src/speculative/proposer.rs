use crate::attention::FlashParams;
use crate::paged_attention::PagedAttentionInputMetadata;
use std::any::Any;
use std::sync::{Arc, Mutex};

use inference_tensor::{Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::paged_attention::PagedAttentionMeta;
use crate::sampler::Sampler;

pub type TargetTokenEmbedder<'a> = dyn Fn(&Tensor) -> Result<Tensor> + 'a;

/// What a draft proposer reads from a running sequence.
pub trait DraftSequence {
    fn id(&self) -> usize;
    fn sampler(&self) -> Arc<Sampler>;
    fn sampling_rng(&self, fallback: &Arc<Mutex<Isaac64Rng>>) -> Arc<Mutex<Isaac64Rng>>;
    fn prompt_tokens(&self) -> usize;
    fn get_toks(&self) -> &[u32];
    /// False when constrained decoding or tool-call parsing makes rejection sampling unsound.
    fn stochastic_verification_allowed(&self) -> bool;
}

pub trait SpeculativeProposePreparation: Any + Send {
    fn as_any(&self) -> &dyn Any;
}

impl<T: Any + Send> SpeculativeProposePreparation for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct SpeculativeProposePrepareCtx<'a> {
    pub seq_ids: &'a [usize],
    pub base_lens: &'a [usize],
    pub target_rows: &'a [(usize, usize)],
}

pub enum SpeculativeKvCache<'a> {
    Paged {
        metadata: &'a PagedAttentionMeta,
        kv_cache: &'a [(Tensor, Tensor)],
    },
}

pub struct SpeculativeProposeBatchCtx<'a> {
    pub proposal_len: usize,
    pub sampled_tokens: &'a [u32],
    pub sampled_tokens_emitted: bool,
    pub seq_ids: &'a [usize],
    pub base_lens: &'a [usize],
    pub sequences: &'a [&'a dyn DraftSequence],
    pub cache: SpeculativeKvCache<'a>,
    pub target_hiddens: Option<Tensor>,
    /// Per active sequence: its row in the last target forward's batch and how many leading rows of
    /// that forward (the sampled anchor plus accepted drafts) the proposer must consume.
    pub target_rows: &'a [(usize, usize)],
    pub preparation: Option<&'a dyn SpeculativeProposePreparation>,
    pub rng: Arc<Mutex<Isaac64Rng>>,
}

/// A step that drafts nothing, whose rows the drafter takes into its context so a later step can draft again:
/// each sequence's committed length and its row and row count in the last target forward, as when proposing.
pub struct SpeculativeFollowCtx<'a> {
    pub seq_ids: &'a [usize],
    pub base_lens: &'a [usize],
    pub target_rows: &'a [(usize, usize)],
    pub cache: SpeculativeKvCache<'a>,
}

/// Outcome of verifying one sequence's staged drafts, in target-batch order.
#[derive(Clone, Copy, Debug)]
pub struct SpeculativeCommitRow {
    pub seq_id: usize,
    pub batch_idx: usize,
    /// Rows of the verify forward that stay committed: the anchor plus accepted drafts.
    pub keep_rows: usize,
    pub accepted_all: bool,
    pub terminal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativePrefillCaptureLayout {
    Dense,
    Packed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeTapSpan {
    capture_batch_idx: usize,
    capture_row_start: usize,
    rows: usize,
}

impl SpeculativeTapSpan {
    pub fn rows(&self) -> usize {
        self.rows
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeTapRouting {
    spans: Vec<SpeculativeTapSpan>,
    capture_rows: usize,
}

impl SpeculativeTapRouting {
    pub fn new(
        layout: SpeculativePrefillCaptureLayout,
        capture_batch: usize,
        capture_rows: usize,
        target_batch_indices: &[usize],
        chunk_ranges: &[(usize, usize)],
    ) -> Result<Self> {
        if target_batch_indices.len() != chunk_ranges.len() {
            inference_tensor::bail!(
                "speculative tap routing has {} batch indices for {} prompt rows",
                target_batch_indices.len(),
                chunk_ranges.len()
            );
        }
        let row_counts = chunk_ranges
            .iter()
            .map(|&(start, end)| {
                let rows = end.checked_sub(start).ok_or_else(|| {
                    inference_tensor::Error::msg(format!(
                        "speculative prompt range ({start}, {end}) is reversed"
                    ))
                })?;
                if rows == 0 {
                    inference_tensor::bail!("speculative prompt range ({start}, {end}) is empty");
                }
                Ok(rows)
            })
            .collect::<Result<Vec<_>>>()?;

        let spans = match layout {
            SpeculativePrefillCaptureLayout::Dense => target_batch_indices
                .iter()
                .zip(row_counts)
                .map(|(&batch_idx, rows)| {
                    if batch_idx >= capture_batch {
                        inference_tensor::bail!(
                            "speculative tap batch row {batch_idx} exceeds capture batch {capture_batch}"
                        );
                    }
                    if rows > capture_rows {
                        inference_tensor::bail!(
                            "speculative prompt has {rows} rows but dense tap capture has {capture_rows}"
                        );
                    }
                    Ok(SpeculativeTapSpan {
                        capture_batch_idx: batch_idx,
                        capture_row_start: 0,
                        rows,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            SpeculativePrefillCaptureLayout::Packed => {
                if capture_batch != 1 {
                    inference_tensor::bail!(
                        "packed speculative tap capture has batch {capture_batch}, expected 1"
                    );
                }
                for (logical_idx, &batch_idx) in target_batch_indices.iter().enumerate() {
                    if batch_idx != logical_idx {
                        inference_tensor::bail!(
                            "packed speculative tap row {logical_idx} maps to target batch {batch_idx}"
                        );
                    }
                }
                let mut row_start = 0usize;
                let mut spans = Vec::with_capacity(row_counts.len());
                for rows in row_counts {
                    spans.push(SpeculativeTapSpan {
                        capture_batch_idx: 0,
                        capture_row_start: row_start,
                        rows,
                    });
                    row_start = row_start.checked_add(rows).ok_or_else(|| {
                        inference_tensor::Error::msg("packed speculative tap row count overflow")
                    })?;
                }
                if row_start != capture_rows {
                    inference_tensor::bail!(
                        "packed speculative prompts have {row_start} rows but tap capture has {capture_rows}"
                    );
                }
                spans
            }
        };
        Ok(Self {
            spans,
            capture_rows,
        })
    }

    pub fn spans(&self) -> &[SpeculativeTapSpan] {
        &self.spans
    }

    pub fn flat_row_indices(&self) -> Result<Vec<u32>> {
        let total_rows = self.spans.iter().try_fold(0usize, |total, span| {
            total.checked_add(span.rows).ok_or_else(|| {
                inference_tensor::Error::msg("speculative tap routing row count overflow")
            })
        })?;
        let mut indices = Vec::with_capacity(total_rows);
        for span in &self.spans {
            let start = span
                .capture_batch_idx
                .checked_mul(self.capture_rows)
                .and_then(|row| row.checked_add(span.capture_row_start))
                .ok_or_else(|| {
                    inference_tensor::Error::msg("speculative tap row index overflow")
                })?;
            let end = start.checked_add(span.rows).ok_or_else(|| {
                inference_tensor::Error::msg("speculative tap row index overflow")
            })?;
            for row in start..end {
                indices.push(u32::try_from(row).map_err(inference_tensor::Error::wrap)?);
            }
        }
        Ok(indices)
    }
}

/// One prompt chunk the target just processed; proposers that keep their own KV cache use it to
/// catch up over the prompt (rows are `[start, end)` per sequence, in target-batch order).
pub struct SpeculativePrefillCtx<'a> {
    pub seq_ids: &'a [usize],
    pub batch_indices: &'a [usize],
    pub tokens: &'a [&'a [u32]],
    pub chunk_ranges: &'a [(usize, usize)],
    pub is_final_prompt_chunk: bool,
    pub cache: SpeculativeKvCache<'a>,
    /// The target's own attention inputs for this chunk; a drafter sharing the block table can run one prefill with them.
    pub target_attention: Option<TargetAttentionInputs<'a>>,
}

#[derive(Clone, Copy)]
pub struct TargetAttentionInputs<'a> {
    pub metadata: &'a PagedAttentionInputMetadata,
    pub flash_params: &'a FlashParams,
}

impl SpeculativePrefillCtx<'_> {
    pub fn capture_layout(&self) -> SpeculativePrefillCaptureLayout {
        self.target_attention
            .map_or(SpeculativePrefillCaptureLayout::Dense, |target| {
                if target.flash_params.packed {
                    SpeculativePrefillCaptureLayout::Packed
                } else {
                    SpeculativePrefillCaptureLayout::Dense
                }
            })
    }
}

#[derive(Clone, Debug)]
pub enum SpeculativeTokens {
    Host(Vec<u32>),
    Device(Tensor),
}

impl Default for SpeculativeTokens {
    fn default() -> Self {
        Self::Host(Vec::new())
    }
}

impl From<Vec<u32>> for SpeculativeTokens {
    fn from(tokens: Vec<u32>) -> Self {
        Self::Host(tokens)
    }
}

impl SpeculativeTokens {
    pub fn from_device(tokens: Tensor) -> Result<Self> {
        if tokens.rank() != 1 {
            inference_tensor::bail!(
                "device speculative tokens must have rank 1, got {:?}",
                tokens.dims()
            );
        }
        Ok(Self::Device(
            tokens
                .to_dtype(inference_tensor::DType::U32)?
                .contiguous()?,
        ))
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Host(tokens) => tokens.len(),
            Self::Device(tokens) => tokens
                .dim(0)
                .expect("device speculative token shape was validated"),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_host(&self) -> Option<&[u32]> {
        match self {
            Self::Host(tokens) => Some(tokens),
            Self::Device(_) => None,
        }
    }

    pub fn as_device(&self) -> Option<&Tensor> {
        match self {
            Self::Host(_) => None,
            Self::Device(tokens) => Some(tokens),
        }
    }

    pub fn materialize(&mut self) -> Result<&[u32]> {
        if let Self::Device(tokens) = self {
            let tokens = tokens.to_vec1::<u32>()?;
            *self = Self::Host(tokens);
        }
        Ok(self
            .as_host()
            .expect("materialized speculative tokens are host-backed"))
    }

    pub fn into_vec(self) -> Result<Vec<u32>> {
        match self {
            Self::Host(tokens) => Ok(tokens),
            Self::Device(tokens) => tokens.to_vec1::<u32>(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeculativeProposal {
    pub tokens: SpeculativeTokens,
    pub distribution: Option<SpeculativeProposalDistribution>,
    /// The tokens' parents when they form a draft tree ([`crate::speculative::SpeculativeTree`]), not a chain.
    pub tree_parents: Option<Vec<i32>>,
}

#[derive(Clone, Debug)]
pub enum SpeculativeProposalDistribution {
    Logits(Tensor),
    SparseProbs(SparseSpeculativeProbs),
}

#[derive(Clone, Debug)]
pub struct SparseSpeculativeProbs {
    token_ids: Tensor,
    probs: Tensor,
}

impl SparseSpeculativeProbs {
    pub fn new(token_ids: Tensor, probs: Tensor) -> Result<Self> {
        let [positions, candidates] = token_ids.dims() else {
            inference_tensor::bail!(
                "sparse speculative token ids must have shape [positions, candidates], got {:?}",
                token_ids.dims()
            );
        };
        if probs.dims() != [*positions, *candidates] {
            inference_tensor::bail!(
                "sparse speculative probability shape {:?} does not match token ids {:?}",
                probs.dims(),
                token_ids.dims()
            );
        }
        if *candidates == 0 {
            inference_tensor::bail!("sparse speculative probabilities must contain candidates");
        }
        Ok(Self {
            token_ids: token_ids.to_dtype(inference_tensor::DType::U32)?,
            probs: probs.to_dtype(inference_tensor::DType::F32)?,
        })
    }

    pub fn positions(&self) -> usize {
        self.token_ids
            .dim(0)
            .expect("validated sparse probability rank")
    }

    pub fn token_ids(&self) -> &Tensor {
        &self.token_ids
    }

    pub fn probs(&self) -> &Tensor {
        &self.probs
    }
}

impl SpeculativeProposal {
    pub fn tree(tree: crate::speculative::SpeculativeTree) -> Self {
        Self {
            tokens: tree.tokens.into(),
            distribution: None,
            tree_parents: Some(tree.parents),
        }
    }

    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens: tokens.into(),
            distribution: None,
            tree_parents: None,
        }
    }

    pub fn from_device(tokens: Tensor) -> Result<Self> {
        Ok(Self {
            tokens: SpeculativeTokens::from_device(tokens)?,
            distribution: None,
            tree_parents: None,
        })
    }

    pub fn with_logits(tokens: Vec<u32>, logits: Tensor) -> Self {
        Self {
            tokens: tokens.into(),
            distribution: Some(SpeculativeProposalDistribution::Logits(logits)),
            tree_parents: None,
        }
    }

    pub fn with_sparse_probs(tokens: Vec<u32>, token_ids: Tensor, probs: Tensor) -> Result<Self> {
        let sparse = SparseSpeculativeProbs::new(token_ids, probs)?;
        if sparse.positions() != tokens.len() {
            inference_tensor::bail!(
                "sparse speculative probabilities have {} positions for {} tokens",
                sparse.positions(),
                tokens.len()
            );
        }
        Ok(Self {
            tokens: tokens.into(),
            distribution: Some(SpeculativeProposalDistribution::SparseProbs(sparse)),
            tree_parents: None,
        })
    }

    pub fn with_device_sparse_probs(
        tokens: Tensor,
        token_ids: Tensor,
        probs: Tensor,
    ) -> Result<Self> {
        let tokens = SpeculativeTokens::from_device(tokens)?;
        let sparse = SparseSpeculativeProbs::new(token_ids, probs)?;
        if sparse.positions() != tokens.len() {
            inference_tensor::bail!(
                "sparse speculative probabilities have {} positions for {} tokens",
                sparse.positions(),
                tokens.len()
            );
        }
        Ok(Self {
            tokens,
            distribution: Some(SpeculativeProposalDistribution::SparseProbs(sparse)),
            tree_parents: None,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

pub struct SpeculativeProposalBatch {
    pub proposals: Vec<SpeculativeProposal>,
}

impl SpeculativeProposalBatch {
    pub fn new(proposals: Vec<SpeculativeProposal>) -> Self {
        Self { proposals }
    }
}

pub trait SpeculativeProposer {
    fn proposal_len(&self) -> usize;

    fn propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
        target_embedder: Option<&TargetTokenEmbedder<'_>>,
    ) -> Result<SpeculativeProposalBatch>;
}

/// As [`sample_draft_rows`], each row drawn from its ranked top-K on Vulkan where its sampler takes that path, with
/// the supports drawn from when every row did (the verifier's proposal distribution; otherwise it ranks the logits).
pub fn sample_ranked_draft_rows(
    logits: &Tensor,
    sequences: &[&dyn DraftSequence],
    contexts: &mut [Vec<u32>],
    rng: &Arc<Mutex<Isaac64Rng>>,
) -> Result<(Vec<u32>, Option<Vec<crate::sampler::RankedProbs>>)> {
    let ranked = logits.device().is_vulkan()
        && sequences
            .iter()
            .all(|seq| !seq.sampler().is_argmax() && seq.stochastic_verification_allowed());
    if !ranked {
        return Ok((sample_draft_rows(logits, sequences, contexts, rng)?, None));
    }
    let batch = sequences.len();
    let mut tokens = Vec::with_capacity(batch);
    let mut supports = Some(Vec::with_capacity(batch));
    for (row, seq) in sequences.iter().enumerate() {
        let row_logits = logits.get(row)?.to_dtype(inference_tensor::DType::F32)?;
        let sequence_rng = seq.sampling_rng(rng);
        let token = match seq.sampler().sample_ranked_draft(
            &row_logits,
            &contexts[row],
            seq.prompt_tokens(),
            sequence_rng.clone(),
        )? {
            Some((token, support)) => {
                if let Some(supports) = supports.as_mut() {
                    supports.push(support);
                }
                token
            }
            None => {
                supports = None;
                seq.sampler()
                    .sample(
                        row_logits,
                        &contexts[row],
                        seq.prompt_tokens(),
                        false,
                        sequence_rng,
                        false,
                        batch > 1,
                    )?
                    .token
            }
        };
        contexts[row].push(token);
        tokens.push(token);
    }
    Ok((tokens, supports))
}

/// Sample one draft token per row of `logits` (`[rows, vocab]`) with each row's own sampler.
pub fn sample_draft_rows(
    logits: &Tensor,
    sequences: &[&dyn DraftSequence],
    contexts: &mut [Vec<u32>],
    rng: &Arc<Mutex<Isaac64Rng>>,
) -> Result<Vec<u32>> {
    let batch = sequences.len();
    if contexts.len() != batch || logits.dim(0)? != batch {
        inference_tensor::bail!(
            "draft sampling batch mismatch: logits={}, contexts={}, sequences={batch}",
            logits.dim(0)?,
            contexts.len()
        );
    }
    let mut tokens = Vec::with_capacity(batch);
    for (row, seq) in sequences.iter().enumerate() {
        let row_logits = logits.get(row)?.to_dtype(inference_tensor::DType::F32)?;
        let sequence_rng = seq.sampling_rng(rng);
        let sampled = seq.sampler().sample(
            row_logits,
            &contexts[row],
            seq.prompt_tokens(),
            false,
            sequence_rng,
            false,
            batch > 1,
        )?;
        contexts[row].push(sampled.token);
        tokens.push(sampled.token);
    }
    Ok(tokens)
}

/// Samples MTP draft steps on the GPU, keeping each step's sparse distribution there for the device verifier.
#[cfg(feature = "cuda")]
pub struct CudaDraftSampler {
    params: Tensor,
    top_ks: Vec<usize>,
}

#[cfg(feature = "cuda")]
impl CudaDraftSampler {
    /// None keeps host sampling: a greedy row, one the GPU sampler cannot serve, or one that bars rejection sampling.
    pub fn new(
        sequences: &[&dyn DraftSequence],
        steps: usize,
        device: &inference_tensor::Device,
        rng: &Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Option<Self>> {
        if !device.is_cuda() || sequences.is_empty() {
            return Ok(None);
        }
        let mut plans = Vec::with_capacity(sequences.len());
        for seq in sequences {
            let plan = seq
                .sampler()
                // drafts are sampled unpenalized; the verifier applies the penalties to its target rows
                .cuda_speculative_sampling_plan_with_penalties(false)
                .filter(|_| seq.stochastic_verification_allowed());
            let Some(plan) = plan else {
                return Ok(None);
            };
            plans.push(plan);
        }
        let mut params = Vec::with_capacity(steps * plans.len());
        for _ in 0..steps {
            for (seq, plan) in sequences.iter().zip(&plans) {
                let sequence_rng = seq.sampling_rng(rng);
                let mut sequence_rng = sequence_rng.lock().expect("could not lock rng mutex");
                params.push(crate::ops::CudaTopKSamplingParams {
                    inverse_temperature: plan.inverse_temperature,
                    top_k: plan.top_k,
                    top_p: plan.top_p,
                    min_p: plan.min_p,
                    uniform: Sampler::draw_cuda_resident_uniform(&mut sequence_rng),
                });
            }
        }
        let rows = params.len();
        let params = Tensor::from_vec(
            crate::ops::cuda_topk_sampling_param_rows(&params)?,
            (rows, crate::ops::CUDA_TOPK_SAMPLING_PARAM_WIDTH),
            device,
        )?;
        Ok(Some(Self {
            params,
            top_ks: plans.iter().map(|plan| plan.top_k).collect(),
        }))
    }

    /// One draft step over `[batch, vocab]` logits: the drafted tokens, and the sample with their distributions.
    pub fn sample(
        &self,
        step: usize,
        logits: &Tensor,
    ) -> Result<(Vec<u32>, crate::ops::CudaDraftSample)> {
        let sample = self.sample_on_device(step, logits)?;
        let tokens = sample.tokens.to_vec1::<u32>()?;
        if tokens.contains(&crate::ops::CUDA_TOP1_INVALID_TOKEN) {
            inference_tensor::bail!("MTP draft sampling found no finite, unfiltered draft token");
        }
        Ok((tokens, sample))
    }

    /// One draft step whose `[batch]` tokens stay on the device; an invalid id marks a row with nothing to draft.
    pub fn sample_on_device(
        &self,
        step: usize,
        logits: &Tensor,
    ) -> Result<crate::ops::CudaDraftSample> {
        let batch = self.top_ks.len();
        crate::ops::cuda_ranked_topk_draft_sample(
            logits,
            &self.params.narrow(0, step * batch, batch)?,
            &self.top_ks,
        )
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{Device, Tensor};

    use super::{
        SparseSpeculativeProbs, SpeculativePrefillCaptureLayout, SpeculativeProposal,
        SpeculativeTapRouting, SpeculativeTapSpan, SpeculativeTokens,
    };

    #[test]
    fn dense_speculative_tap_routing_preserves_target_batch_rows() {
        let routing = SpeculativeTapRouting::new(
            SpeculativePrefillCaptureLayout::Dense,
            3,
            5,
            &[2, 0],
            &[(7, 10), (4, 9)],
        )
        .unwrap();

        assert_eq!(
            routing.spans(),
            &[
                SpeculativeTapSpan {
                    capture_batch_idx: 2,
                    capture_row_start: 0,
                    rows: 3,
                },
                SpeculativeTapSpan {
                    capture_batch_idx: 0,
                    capture_row_start: 0,
                    rows: 5,
                },
            ]
        );
        assert_eq!(
            routing.flat_row_indices().unwrap(),
            vec![10, 11, 12, 0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn packed_speculative_tap_routing_uses_cumulative_rows() {
        let routing = SpeculativeTapRouting::new(
            SpeculativePrefillCaptureLayout::Packed,
            1,
            8,
            &[0, 1],
            &[(7, 10), (4, 9)],
        )
        .unwrap();

        assert_eq!(
            routing.spans(),
            &[
                SpeculativeTapSpan {
                    capture_batch_idx: 0,
                    capture_row_start: 0,
                    rows: 3,
                },
                SpeculativeTapSpan {
                    capture_batch_idx: 0,
                    capture_row_start: 3,
                    rows: 5,
                },
            ]
        );
        assert_eq!(
            routing.flat_row_indices().unwrap(),
            (0..8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn speculative_tap_routing_rejects_inconsistent_packed_metadata() {
        assert!(
            SpeculativeTapRouting::new(
                SpeculativePrefillCaptureLayout::Packed,
                2,
                8,
                &[0, 1],
                &[(0, 3), (0, 5)],
            )
            .is_err()
        );
        assert!(
            SpeculativeTapRouting::new(
                SpeculativePrefillCaptureLayout::Packed,
                1,
                9,
                &[0, 1],
                &[(0, 3), (0, 5)],
            )
            .is_err()
        );
        assert!(
            SpeculativeTapRouting::new(
                SpeculativePrefillCaptureLayout::Packed,
                1,
                8,
                &[1, 0],
                &[(0, 3), (0, 5)],
            )
            .is_err()
        );
    }

    #[test]
    fn sparse_probabilities_validate_shape_and_proposal_length() {
        let ids = Tensor::from_vec(vec![1u32, 2, 3, 4], (2, 2), &Device::Cpu).unwrap();
        let probs = Tensor::from_vec(vec![0.25f32, 0.75, 0.6, 0.4], (2, 2), &Device::Cpu).unwrap();
        let proposal =
            SpeculativeProposal::with_sparse_probs(vec![2, 3], ids.clone(), probs.clone()).unwrap();
        assert!(proposal.distribution.is_some());

        assert!(
            SpeculativeProposal::with_sparse_probs(vec![2], ids.clone(), probs.clone()).is_err()
        );
        assert!(
            SparseSpeculativeProbs::new(
                ids,
                Tensor::zeros((2, 3), inference_tensor::DType::F32, &Device::Cpu).unwrap(),
            )
            .is_err()
        );
        assert!(
            SparseSpeculativeProbs::new(
                Tensor::zeros((2, 0), inference_tensor::DType::U32, &Device::Cpu).unwrap(),
                Tensor::zeros((2, 0), inference_tensor::DType::F32, &Device::Cpu).unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn device_tokens_materialize_without_changing_length() {
        let tensor = Tensor::from_vec(vec![7u32, 8, 9], 3, &Device::Cpu).unwrap();
        let mut tokens = SpeculativeTokens::from_device(tensor).unwrap();
        assert_eq!(tokens.len(), 3);
        assert!(tokens.as_host().is_none());
        assert_eq!(tokens.materialize().unwrap(), &[7, 8, 9]);
        assert!(tokens.as_device().is_none());
        assert_eq!(tokens.len(), 3);
    }

    #[test]
    fn device_tokens_require_one_row() {
        let tensor = Tensor::zeros((1, 3), inference_tensor::DType::U32, &Device::Cpu).unwrap();
        assert!(SpeculativeTokens::from_device(tensor).is_err());
    }
}
