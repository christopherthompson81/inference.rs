#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock, Mutex},
};

use inference_tensor::{Device, Error, Result, Tensor};

use rand::distr::{Distribution, weighted::WeightedIndex};
use rand_isaac::Isaac64Rng;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use serde::Serialize;
use tokenizers::Tokenizer;

static DRY_SEQUENCE_BREAKERS: LazyLock<Vec<String>> =
    LazyLock::new(|| ["\n", ":", "\"", "*"].map(String::from).to_vec());
const SUPPRESS_TOKEN_LOGIT_BIAS: f32 = -1.0e9;
// a nucleus without top-k is ranked from this many candidates, growing by this factor until it covers top-p
const NUCLEUS_FIRST_CANDIDATES: usize = 256;
const NUCLEUS_GROWTH: usize = 8;

#[derive(Clone, Debug, Default, Serialize, inference_json::FromJson, PartialEq)]
/// Optional generation defaults parsed from a model's `generation_config.json`.
///
/// These defaults are descriptive and opt-in: consumers may choose to apply them,
/// partially apply them, or ignore them entirely.
pub struct ModelGenerationDefaults {
    pub do_sample: Option<bool>,
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub max_length: Option<usize>,
    pub suppress_tokens: Option<Vec<u32>>,
    pub no_repeat_ngram_size: Option<usize>,
}

impl ModelGenerationDefaults {
    pub fn is_empty(&self) -> bool {
        self.do_sample.is_none()
            && self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.repetition_penalty.is_none()
            && self.max_new_tokens.is_none()
            && self.max_length.is_none()
            && self.suppress_tokens.is_none()
            && self.no_repeat_ngram_size.is_none()
    }
}

/// What ends a generation besides EOS: strings, and token ids.
#[derive(Clone, Debug, Default, Serialize, inference_json::FromJson)]
pub struct StopTokens {
    pub seqs: Vec<String>,
    pub ids: Vec<u32>,
}

#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
/// Sampling params are used to control sampling.
pub struct SamplingParams {
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub top_n_logprobs: usize,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub stop_toks: Option<StopTokens>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub max_len: Option<usize>,
    pub logits_bias: Option<HashMap<u32, f32>>,
    pub n_choices: usize,
    pub dry_params: Option<DrySamplingParams>,
    /// No n-gram of this length occurs twice in the prompt and output together (transformers' `no_repeat_ngram_size`).
    #[serde(default)]
    pub no_repeat_ngram_size: Option<usize>,
    /// Reasoning tokens a reply thinks for before its end-of-reasoning token is pushed up, more with each token past.
    #[serde(default)]
    pub thinking_budget: Option<usize>,
}

impl SamplingParams {
    /// This sets up the parameters so that there is:
    /// - No temperature, topk, topp, minp
    /// - No penalties, stop tokens, or logit bias
    /// - No maximum length
    ///
    /// Unlike [`Self::deterministic`], this does not force `top_k = 1`.
    pub fn neutral() -> Self {
        Self {
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            top_n_logprobs: 0,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop_toks: None,
            ignore_eos: false,
            max_len: None,
            thinking_budget: None,
            logits_bias: None,
            n_choices: 1,
            dry_params: None,
            no_repeat_ngram_size: None,
        }
    }

    /// This sets up the parameters so that there is:
    /// - No temperature, topk, topp, minp
    /// - No penalties, stop tokens, or logit bias
    /// - No maximum length
    pub fn deterministic() -> Self {
        Self {
            temperature: None,
            top_k: Some(1),
            top_p: None,
            min_p: None,
            top_n_logprobs: 0,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop_toks: None,
            ignore_eos: false,
            max_len: None,
            logits_bias: None,
            n_choices: 1,
            dry_params: None,
            no_repeat_ngram_size: None,
            thinking_budget: None,
        }
    }

    /// Fills the sampling fields a request left unset from the model's generation defaults.
    pub fn fill_model_defaults(&mut self, defaults: &ModelGenerationDefaults) {
        let mut filled = SamplingParams::neutral();
        filled.apply_model_defaults(defaults);
        self.temperature = self.temperature.or(filled.temperature);
        self.top_k = self.top_k.or(filled.top_k);
        self.top_p = self.top_p.or(filled.top_p);
        self.min_p = self.min_p.or(filled.min_p);
        self.repetition_penalty = self.repetition_penalty.or(filled.repetition_penalty);
        self.no_repeat_ngram_size = self.no_repeat_ngram_size.or(filled.no_repeat_ngram_size);
        if let Some(defaults_bias) = filled.logits_bias {
            let logits_bias = self.logits_bias.get_or_insert_with(HashMap::new);
            for (token, bias) in defaults_bias {
                logits_bias.entry(token).or_insert(bias);
            }
        }
    }

    /// Applies model-level generation defaults onto this request-local sampler config.
    ///
    /// This is opt-in and only updates fields that the model default explicitly provides.
    pub fn apply_model_defaults(&mut self, defaults: &ModelGenerationDefaults) {
        if defaults.do_sample == Some(false) {
            self.temperature = None;
            self.top_k = Some(1);
            self.top_p = None;
            self.min_p = None;
        } else {
            if let Some(temperature) = defaults.temperature {
                self.temperature = Some(temperature);
            }
            if let Some(top_k) = defaults.top_k {
                self.top_k = if top_k == 0 { None } else { Some(top_k) };
            }
            if let Some(top_p) = defaults.top_p {
                self.top_p = Some(top_p);
            }
            if let Some(min_p) = defaults.min_p {
                self.min_p = Some(min_p);
            }
        }
        if let Some(repetition_penalty) = defaults.repetition_penalty {
            self.repetition_penalty = Some(repetition_penalty);
        }
        if let Some(size) = defaults.no_repeat_ngram_size {
            self.no_repeat_ngram_size = (size > 0).then_some(size);
        }
        if let Some(max_new_tokens) = defaults.max_new_tokens {
            self.max_len = Some(max_new_tokens);
        }
        if let Some(suppress_tokens) = &defaults.suppress_tokens {
            let logits_bias = self.logits_bias.get_or_insert_with(HashMap::new);
            for token in suppress_tokens {
                logits_bias
                    .entry(*token)
                    .or_insert(SUPPRESS_TOKEN_LOGIT_BIAS);
            }
        }
    }
}

/// Parameters for DRY (Don't Repeat Yourself) sampling to reduce repetition.
#[derive(Clone, Debug, Serialize, inference_json::FromJson)]
pub struct DrySamplingParams {
    pub sequence_breakers: Vec<String>,
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
}

impl DrySamplingParams {
    pub fn new_with_defaults(
        multiplier: f32,
        sequence_breakers: Option<Vec<String>>,
        base: Option<f32>,
        allowed_length: Option<usize>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            base: base.unwrap_or(1.75),
            allowed_length: allowed_length.unwrap_or(2),
            sequence_breakers: sequence_breakers.unwrap_or(DRY_SEQUENCE_BREAKERS.clone()),
            multiplier,
        })
    }
}

impl Default for DrySamplingParams {
    fn default() -> Self {
        Self {
            multiplier: 0.0,
            base: 1.75,
            allowed_length: 2,
            sequence_breakers: DRY_SEQUENCE_BREAKERS.clone(),
        }
    }
}

#[derive(Clone, Debug)]
struct DrySamplingParamsInner {
    pub sequence_breakers: HashSet<u32>,
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
}

impl DrySamplingParamsInner {
    pub fn from(other: DrySamplingParams, tokenizer: &Tokenizer) -> anyhow::Result<Self> {
        Ok(Self {
            base: other.base,
            allowed_length: other.allowed_length,
            sequence_breakers: HashSet::from_iter(
                other
                    .sequence_breakers
                    .into_iter()
                    .map(|breaker| {
                        tokenizer
                            // Prefix with 'a' to get the correct encoding of the token at the end of a text.
                            //
                            // FIXME: This is a hack. See https://github.com/LostRuins/koboldcpp/pull/982
                            //        for the correct solution which covers multi-token sequence breakers
                            //        and ambiguous encodings.
                            .encode_fast(["a", &breaker].concat(), true)
                            .map_err(anyhow::Error::msg)
                            .map(|enc| {
                                let ids = enc.get_ids();
                                if !ids.is_empty() {
                                    Some(ids[ids.len() - 1])
                                } else {
                                    None
                                }
                            })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>(),
            ),
            multiplier: other.multiplier,
        })
    }
}

/// Customizable logits processor.
///
/// # Example
/// ```rust
/// use std::{sync::Arc, ops::Mul};
/// use inference_nn::sampler::CustomLogitsProcessor;
/// use inference_tensor::{Result, Tensor};
///
/// struct ThresholdLogitsProcessor;
/// impl CustomLogitsProcessor for ThresholdLogitsProcessor {
///     fn apply(&self, logits: &Tensor, _context: &[u32]) -> Result<Tensor> {
///         // Mask is 1 for true, 0 for false.
///         let mask = logits.ge(0.5)?;
///         logits.broadcast_mul(&mask.to_dtype(logits.dtype())?)
///     }
/// }
/// let processor1: Arc<dyn CustomLogitsProcessor> = Arc::new(|logits: &Tensor, _context: &[u32]| logits * 1.23);
/// let processor2: Arc<dyn CustomLogitsProcessor> = Arc::new(ThresholdLogitsProcessor);
/// ```
pub trait CustomLogitsProcessor: Send + Sync {
    /// Logits and sequence context (prompt and generated tokens), returning modified tokens.
    fn apply(&self, logits: &Tensor, context: &[u32]) -> Result<Tensor>;
}

impl<T: Fn(&Tensor, &[u32]) -> Result<Tensor> + Send + Sync> CustomLogitsProcessor for T {
    fn apply(&self, logits: &Tensor, context: &[u32]) -> Result<Tensor> {
        self(logits, context)
    }
}

// the end-of-reasoning logit's push per token past the budget, and its cap: past it the token is all but certain
const REASONING_BUDGET_BIAS_PER_TOKEN: f32 = 0.5;
const REASONING_BUDGET_MAX_BIAS: f32 = 30.0;

/// Pushes up `close` once the open reasoning block has run `budget` tokens without it, so the model ends its thinking
/// at a point of its choosing soon after rather than mid-word.
pub struct ReasoningBudget {
    /// Where the block's text begins in the context.
    pub start: usize,
    /// The marker that opens another block, when it is one token.
    pub open: Option<u32>,
    pub close: Vec<u32>,
    pub budget: usize,
}

impl ReasoningBudget {
    /// The token of `close` due after `context` and its bias; None outside a reasoning block or within the budget.
    pub fn bias(&self, context: &[u32]) -> Option<(u32, f32)> {
        let thought = context.get(self.start..)?;
        let reopened = thought
            .iter()
            .rposition(|&token| Some(token) == self.open)
            .map_or(0, |at| at + 1);
        let thought = &thought[reopened..];
        if thought
            .windows(self.close.len())
            .any(|tokens| tokens == self.close)
        {
            return None;
        }
        let past = thought.len().checked_sub(self.budget)?;
        let written = (1..self.close.len())
            .rev()
            .find(|&len| thought.ends_with(&self.close[..len]));
        if let Some(written) = written {
            return Some((self.close[written], REASONING_BUDGET_MAX_BIAS));
        }
        #[allow(clippy::cast_precision_loss)]
        let bias = (past + 1) as f32 * REASONING_BUDGET_BIAS_PER_TOKEN;
        Some((self.close[0], bias.min(REASONING_BUDGET_MAX_BIAS)))
    }
}

impl CustomLogitsProcessor for ReasoningBudget {
    fn apply(&self, logits: &Tensor, context: &[u32]) -> Result<Tensor> {
        let Some((close, bias)) = self.bias(context) else {
            return Ok(logits.clone());
        };
        let mut values = logits.to_vec1::<f32>()?;
        if let Some(value) = values.get_mut(close as usize) {
            *value += bias;
        }
        Tensor::from_vec(values, logits.shape(), logits.device())
    }
}

/// Bans each token that would complete an n-gram of `0`'s length already in the context.
pub struct NoRepeatNgram(pub usize);

impl NoRepeatNgram {
    /// The tokens the next position may not take.
    pub fn banned(&self, context: &[u32]) -> Vec<u32> {
        let n = self.0;
        if n == 0 || context.len() + 1 < n {
            return Vec::new();
        }
        let prefix = &context[context.len() + 1 - n..];
        context
            .windows(n)
            .filter(|ngram| &ngram[..n - 1] == prefix)
            .map(|ngram| ngram[n - 1])
            .collect()
    }
}

impl CustomLogitsProcessor for NoRepeatNgram {
    fn apply(&self, logits: &Tensor, context: &[u32]) -> Result<Tensor> {
        let banned = self.banned(context);
        if banned.is_empty() {
            return Ok(logits.clone());
        }
        let mut values = logits.to_vec1::<f32>()?;
        for token in banned {
            if let Some(value) = values.get_mut(token as usize) {
                *value = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(values, logits.shape(), logits.device())
    }
}

/// Sampler for sampling.
#[derive(Clone)]
pub struct Sampler {
    temperature: Option<f64>,
    top_n_logprobs: usize,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    dry_params: Option<DrySamplingParamsInner>,
    top_k: i64,
    top_p: f64,
    min_p: f64,
    logits_bias: HashMap<u32, f32>,
    logits_processors: Vec<Arc<dyn CustomLogitsProcessor>>,
    #[cfg(feature = "cuda")]
    top1_cache: Arc<Mutex<Option<crate::ops::CudaTop1LogitsWorkspace>>>,
    #[cfg(feature = "cuda")]
    topk_sampling_cache: Arc<Mutex<Option<crate::ops::CudaTopKSamplingWorkspace>>>,
    // `logits_bias` as a dense row on the device the logits are on, made once
    device_bias: Arc<Mutex<Option<Tensor>>>,
}

#[derive(Clone, Copy, Debug)]
pub enum DeviceSamplingKind {
    Greedy,
    TopK {
        k: usize,
    },
    Categorical,
    /// Top-p and/or min-p over the whole vocabulary, without a top-k bound.
    Nucleus,
}

#[cfg(feature = "cuda")]
pub struct CudaTop1BatchCompletion {
    pub token_ids: Vec<u32>,
    pub packed: Option<Vec<[f32; crate::ops::CUDA_TOP1_PACKED_WIDTH]>>,
}

#[cfg(feature = "cuda")]
pub struct CudaTop1BatchSubmission {
    cache: Arc<Mutex<Option<crate::ops::CudaTop1LogitsWorkspace>>>,
    submission: Option<crate::ops::CudaTop1Submission>,
}

#[cfg(feature = "cuda")]
impl CudaTop1BatchSubmission {
    pub fn batch_size(&self) -> usize {
        self.submission
            .as_ref()
            .expect("CUDA top-1 submission was already completed")
            .batch_size()
    }

    pub fn wait_on(
        &self,
        stream: &Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<()> {
        let mut cache = self.cache.lock().unwrap();
        crate::ops::cuda_top1_device_tokens_wait_on(
            cache
                .as_mut()
                .expect("CUDA top-1 workspace exists while its submission is active"),
            self.submission
                .as_ref()
                .expect("CUDA top-1 submission was already completed"),
            stream,
        )
    }

    pub fn release_after(
        &self,
        stream: &Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<()> {
        let mut cache = self.cache.lock().unwrap();
        crate::ops::cuda_top1_device_tokens_release_after(
            cache
                .as_mut()
                .expect("CUDA top-1 workspace exists while its submission is active"),
            self.submission
                .as_ref()
                .expect("CUDA top-1 submission was already completed"),
            stream,
        )
    }

    pub fn complete(mut self) -> Result<CudaTop1BatchCompletion> {
        let submission = self
            .submission
            .as_ref()
            .expect("CUDA top-1 submission was already completed");
        submission.wait()?;
        let (token_ids, packed) = {
            let mut cache = self.cache.lock().unwrap();
            let completion = crate::ops::cuda_top1_submission_complete(
                cache
                    .as_mut()
                    .expect("CUDA top-1 workspace exists while its submission is active"),
                submission,
            )?;
            let token_ids = completion.token_ids().to_vec();
            let packed = completion.packed().map(|values| {
                values
                    .as_chunks::<{ crate::ops::CUDA_TOP1_PACKED_WIDTH }>()
                    .0
                    .iter()
                    .map(|row| [row[0], row[1]])
                    .collect()
            });
            (token_ids, packed)
        };
        self.submission = None;
        if packed.is_none() && token_ids.contains(&crate::ops::CUDA_TOP1_INVALID_TOKEN) {
            inference_tensor::bail!("invalid CUDA top-1 output");
        }
        Ok(CudaTop1BatchCompletion { token_ids, packed })
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaTop1BatchSubmission {
    fn drop(&mut self) {
        let Some(submission) = self.submission.take() else {
            return;
        };
        let _ = submission.wait();
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(workspace) = cache.as_mut() {
            let _ = crate::ops::cuda_top1_submission_cancel(workspace, &submission);
        }
    }
}

#[cfg(feature = "cuda")]
pub struct CudaTopKBatchSubmission {
    cache: Arc<Mutex<Option<crate::ops::CudaTopKSamplingWorkspace>>>,
    submission: Option<crate::ops::CudaTopKSamplingSubmission>,
}

#[cfg(feature = "cuda")]
impl CudaTopKBatchSubmission {
    pub fn batch_size(&self) -> usize {
        self.submission
            .as_ref()
            .expect("CUDA top-k submission was already completed")
            .batch_size()
    }

    pub fn wait_on(
        &self,
        stream: &Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<()> {
        let mut cache = self.cache.lock().unwrap();
        crate::ops::cuda_topk_sampling_device_tokens_wait_on(
            cache
                .as_mut()
                .expect("CUDA top-k workspace exists while its submission is active"),
            self.submission
                .as_ref()
                .expect("CUDA top-k submission was already completed"),
            stream,
        )
    }

    pub fn release_after(
        &self,
        stream: &Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<()> {
        let mut cache = self.cache.lock().unwrap();
        crate::ops::cuda_topk_sampling_device_tokens_release_after(
            cache
                .as_mut()
                .expect("CUDA top-k workspace exists while its submission is active"),
            self.submission
                .as_ref()
                .expect("CUDA top-k submission was already completed"),
            stream,
        )
    }

    pub fn complete(mut self) -> Result<Vec<u32>> {
        let submission = self
            .submission
            .as_ref()
            .expect("CUDA top-k submission was already completed");
        submission.wait()?;
        let token_ids = {
            let mut cache = self.cache.lock().unwrap();
            crate::ops::cuda_topk_sampling_submission_complete(
                cache
                    .as_mut()
                    .expect("CUDA top-k workspace exists while its submission is active"),
                submission,
            )?
            .token_ids()
            .to_vec()
        };
        self.submission = None;
        Ok(token_ids)
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaTopKBatchSubmission {
    fn drop(&mut self) {
        let Some(submission) = self.submission.take() else {
            return;
        };
        let _ = submission.wait();
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(workspace) = cache.as_mut() {
            let _ = crate::ops::cuda_topk_sampling_submission_cancel(workspace, &submission);
        }
    }
}

impl DeviceSamplingKind {
    pub fn is_argmax(self) -> bool {
        matches!(self, Self::Greedy | Self::TopK { k: 1 })
    }
}

/// Repetition, frequency and presence penalties as the CUDA paths apply them; neutral values are 1, 0 and 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaPenalties {
    pub repetition: f32,
    pub frequency: f32,
    pub presence: f32,
}

/// A sequence's token counts on the device for its penalties: every token it holds (seen) and those it generated,
/// updated with the tokens added since the last step rather than rebuilt from the whole context.
#[cfg(feature = "cuda")]
pub struct CudaPenaltyCounts {
    seen: Tensor,
    generated: Tensor,
    synced_len: usize,
    last_token: Option<u32>,
}

#[cfg(feature = "cuda")]
impl CudaPenaltyCounts {
    fn new(vocab: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            seen: Tensor::zeros(vocab, inference_tensor::DType::F32, device)?,
            generated: Tensor::zeros(vocab, inference_tensor::DType::F32, device)?,
            synced_len: 0,
            last_token: None,
        })
    }

    // tokens past the vocab carry no penalty, as on the host path
    fn add(&mut self, tokens: &[u32], first_generated: usize) -> Result<()> {
        let vocab = self.seen.dim(0)? as u32;
        let device = self.seen.device().clone();
        let counted = |tokens: &[u32]| -> Result<Option<(Tensor, Tensor)>> {
            let ids: Vec<u32> = tokens.iter().copied().filter(|&t| t < vocab).collect();
            if ids.is_empty() {
                return Ok(None);
            }
            let n = ids.len();
            Ok(Some((
                Tensor::from_vec(ids, n, &device)?,
                Tensor::ones(n, inference_tensor::DType::F32, &device)?,
            )))
        };
        if let Some((ids, ones)) = counted(tokens)? {
            self.seen = self.seen.index_add(&ids, &ones, 0)?;
        }
        if let Some((ids, ones)) = counted(&tokens[first_generated.min(tokens.len())..])? {
            self.generated = self.generated.index_add(&ids, &ones, 0)?;
        }
        Ok(())
    }

    /// `[rows, vocab]` logits (any float dtype) penalized as F32 for a sequence holding `tokens`, its first
    /// `prompt_len` the prompt; row `j` also counts `drafts[..j]`.
    pub fn penalize(
        counts: &mut Option<Self>,
        logits: &Tensor,
        tokens: &[u32],
        prompt_len: usize,
        drafts: Option<&Tensor>,
        penalties: CudaPenalties,
    ) -> Result<Tensor> {
        let vocab = logits.dim(1)?;
        // a shorter or rewritten history (a reset sequence) rebuilds the counts
        let stale = counts.as_ref().is_none_or(|c| {
            c.seen.dim(0).ok() != Some(vocab)
                || c.synced_len > tokens.len()
                || c.synced_len > 0 && c.last_token != tokens.get(c.synced_len - 1).copied()
        });
        if stale {
            *counts = Some(Self::new(vocab, logits.device())?);
        }
        let state = counts.as_mut().expect("the counts were just created");
        let start = state.synced_len;
        if start < tokens.len() {
            state.add(&tokens[start..], prompt_len.saturating_sub(start))?;
            state.synced_len = tokens.len();
            state.last_token = tokens.last().copied();
        }
        crate::ops::cuda_apply_dense_penalties_f32(
            &logits.to_dtype(inference_tensor::DType::F32)?,
            &state.seen,
            &state.generated,
            drafts,
            penalties,
        )
    }
}

/// The largest top-k a device sampler takes: CUDA's kernel bound; none on a build without it.
#[cfg(feature = "cuda")]
pub const RESIDENT_TOPK_MAX_K: usize = crate::ops::CUDA_TOPK_MAX_K;
#[cfg(not(feature = "cuda"))]
pub const RESIDENT_TOPK_MAX_K: usize = 0;

#[derive(Clone, Copy, Debug)]
pub struct DeviceSamplingPlan {
    pub kind: DeviceSamplingKind,
    pub inverse_temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug)]
pub struct CudaSpeculativeSamplingPlan {
    pub inverse_temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

#[cfg(feature = "cuda")]
impl CudaSpeculativeSamplingPlan {
    /// Verified against a ranked top-k of the target: a top-k bound, or top-p / min-p over the whole vocabulary.
    pub fn uses_ranked_target(&self) -> bool {
        self.top_k > 0 || is_active_filter(self.top_p) || is_active_filter(self.min_p)
    }

    /// The ranked width this row needs; an unbounded (nucleus) row takes the widest ranked top-k.
    pub fn ranked_width(&self, vocab: usize) -> usize {
        if self.top_k > 0 {
            self.top_k
        } else {
            crate::ops::cuda_topk_ranked_packed_max_k(vocab).unwrap_or(0)
        }
    }
}

/// Whether a top-p or min-p value filters anything, judged at the f32 precision the device samplers run at.
pub fn is_active_filter(value: f32) -> bool {
    value > 0.0 && value < 1.0
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson, PartialEq)]
/// Top-n logprobs element
pub struct TopLogprob {
    pub token: u32,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Logprobs {
    pub token: u32,
    pub logprob: f32,
    pub top_logprobs: Option<Vec<TopLogprob>>,
}

pub struct SpeculativeProbs {
    pub sampling: Vec<f32>,
    pub reporting: Vec<f32>,
}

/// A speculative row's filtered distribution over its ranked top-K: the tokens, most likely first, their normalized
/// sampling probabilities and their full-vocabulary ones.
pub struct RankedProbs {
    pub tokens: Vec<u32>,
    pub sampling: Vec<f32>,
    pub reporting: Vec<f32>,
}

impl RankedProbs {
    /// As the CPU's speculative probabilities over a `vocab` row, zero off the support.
    pub fn dense(&self, vocab: usize) -> SpeculativeProbs {
        let (mut sampling, mut reporting) = (vec![0.0; vocab], vec![0.0; vocab]);
        for (i, &token) in self.tokens.iter().enumerate() {
            sampling[token as usize] = self.sampling[i];
            reporting[token as usize] = self.reporting[i];
        }
        SpeculativeProbs {
            sampling,
            reporting,
        }
    }
}

/// Comparator for descending order by probability (second element of tuple).
#[inline]
fn cmp_desc_by_prob(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| a.0.cmp(&b.0))
}

/// Returns the top-k (index, probability) pairs from `probs`, sorted in descending order.
/// Uses partial sort (O(n) + O(k log k)) instead of full sort (O(n log n)).
///
/// If `k >= probs.len()`, returns all elements sorted.
/// Also zeros out elements in `probs` beyond top-k if `zero_rest` is true.
fn partial_sort_top_k(probs: &mut [f32], k: usize, zero_rest: bool) -> Vec<(u32, f32)> {
    let n = probs.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }

    // Build (index, probability) pairs
    let mut idx_probs: Vec<(u32, f32)> = (0..n as u32).map(|i| (i, probs[i as usize])).collect();

    let k = k.min(n);

    if k < n {
        // Partial sort: partition so top k elements are in first k positions
        // select_nth_unstable_by places the k-1th largest at position k-1,
        // with all larger elements before it (unsorted) and smaller after
        idx_probs.select_nth_unstable_by(k - 1, cmp_desc_by_prob);

        if zero_rest {
            // Zero out elements beyond top-k
            for (idx, _) in idx_probs[k..].iter() {
                probs[*idx as usize] = 0.0;
            }
        }

        // Truncate to top k
        idx_probs.truncate(k);
    }

    // Sort just the top k elements (descending by probability)
    idx_probs.sort_unstable_by(cmp_desc_by_prob);

    idx_probs
}

/// The candidates a top-k / top-p / min-p filter reads, most likely first, and the top-p cutoff over what top-k keeps;
/// everything past the candidates is zeroed in `probs`. Without top-k, top-p ranks only a prefix that grows until its
/// mass reaches the cutoff (the nucleus is the same as a full sort's; a 131K vocabulary's sort cost ~25 ms a token).
fn kp_candidates(probs: &mut [f32], top_k: i64, top_p: f32) -> (Vec<(u32, f32)>, f32) {
    let nucleus = top_p > 0.0 && top_p < 1.0;
    if top_k > 0 || !nucleus {
        let k = if top_k > 0 {
            top_k as usize
        } else {
            probs.len()
        };
        let idx_probs = partial_sort_top_k(probs, k, true);
        let cutoff = top_p_cutoff(top_p, idx_probs.iter().map(|(_, p)| *p));
        return (idx_probs, cutoff);
    }
    let n = probs.len();
    let cutoff = top_p_cutoff(top_p, probs.iter().copied());
    #[allow(clippy::cast_possible_truncation)]
    let mut idx_probs: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, p)| (i as u32, *p))
        .collect();
    let mut m = NUCLEUS_FIRST_CANDIDATES.min(n);
    loop {
        if m < n {
            idx_probs.select_nth_unstable_by(m - 1, cmp_desc_by_prob);
        }
        idx_probs[..m].sort_unstable_by(cmp_desc_by_prob);
        if m == n || idx_probs[..m].iter().map(|(_, p)| *p).sum::<f32>() >= cutoff {
            for (idx, _) in &idx_probs[m..] {
                probs[*idx as usize] = 0.0;
            }
            idx_probs.truncate(m);
            return (idx_probs, cutoff);
        }
        m = (m * NUCLEUS_GROWTH).min(n);
    }
}

/// Find the index of the maximum element in a slice. O(n) scan.
#[inline]
fn argmax_f32(values: &[f32]) -> Result<u32> {
    let mut best_index = None;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() || value == f32::INFINITY {
            inference_tensor::bail!("argmax received invalid logits");
        }
        if value > best_value {
            best_index = Some(index);
            best_value = value;
        }
    }
    if best_value == f32::NEG_INFINITY {
        inference_tensor::bail!("argmax received no finite logits");
    }
    Ok(best_index.expect("finite argmax value exists") as u32)
}

/// Nucleus mass measured on the distribution renormalized over the surviving top-k set (HF, vLLM, llama.cpp).
fn top_p_cutoff(top_p: f32, kept_probs: impl Iterator<Item = f32>) -> f32 {
    top_p * kept_probs.sum::<f32>()
}

/// A row's filtered distribution over the device's ranked top-K, most likely first: the tokens, their full-vocab
/// probabilities and what the filters keep of them (unnormalized).
struct RankedSupport {
    tokens: Vec<u32>,
    reporting: Vec<f32>,
    sampling: Vec<f32>,
}

/// The CPU's top-k, top-p and min-p rules over a packed ranked row (`2 K + 2` floats: values, indices, normalizer,
/// scaled max), or `None` where they would keep a token past its K: a nucleus or min-p cut beyond them.
fn ranked_support(
    packed: &[f32],
    inv_temperature: f32,
    top_k: i64,
    top_p: f32,
    min_p: f32,
) -> Option<RankedSupport> {
    let width = (packed.len().checked_sub(2)?) / 2;
    let k = if top_k > 0 { top_k as usize } else { width };
    let (denom, scaled_max) = (packed[2 * width], packed[2 * width + 1]);
    if k > width || !(denom > 0.0 && denom.is_finite() && scaled_max.is_finite()) {
        return None;
    }
    let tokens = packed[width..width + k].iter().map(|&i| i as u32).collect();
    let reporting: Vec<f32> = packed[..k]
        .iter()
        .map(|&v| (v * inv_temperature - scaled_max).exp() / denom)
        .collect();
    let mut sampling = reporting.clone();
    let (top_p_on, min_p_on) = (top_p > 0.0 && top_p < 1.0, min_p > 0.0 && min_p < 1.0);
    let mut nucleus_within = false;
    if top_p_on {
        // the CPU's cutoff is a share of what the top-k keeps, the whole vocabulary without one
        let kept = if top_k > 0 {
            reporting.iter().sum::<f32>()
        } else {
            1.0
        };
        let cutoff = top_p * kept;
        let mut cumsum = 0.0f32;
        for prob in &mut sampling {
            if cumsum >= cutoff {
                *prob = 0.0;
            } else {
                cumsum += *prob;
            }
        }
        nucleus_within = cumsum >= cutoff;
    }
    let mut min_p_within = false;
    if min_p_on {
        let threshold = reporting[0] * min_p;
        for (prob, &full) in sampling.iter_mut().zip(&reporting) {
            if threshold >= full {
                *prob = 0.0;
            }
        }
        min_p_within = reporting[k - 1] <= threshold;
    }
    (top_k > 0 || nucleus_within || min_p_within).then_some(RankedSupport {
        tokens,
        reporting,
        sampling,
    })
}

#[cfg(all(feature = "cuda", test))]
fn weighted_index_from_unit_f32(weights: &[f32], unit: f32) -> Result<usize> {
    if weights.is_empty() || !unit.is_finite() || !(0.0..1.0).contains(&unit) {
        inference_tensor::bail!("invalid resident sampling weights or uniform");
    }
    let mut total = 0.0f32;
    for &weight in weights {
        if !weight.is_finite() || weight < 0.0 {
            inference_tensor::bail!("invalid resident sampling weight");
        }
        total += weight;
    }
    if !total.is_finite() || total <= 0.0 {
        inference_tensor::bail!("resident sampling weights have no positive mass");
    }

    let chosen = unit * total;
    let mut cumulative = 0.0f32;
    let mut last_positive = None;
    for (index, &weight) in weights.iter().enumerate() {
        cumulative += weight;
        if weight > 0.0 {
            last_positive = Some(index);
        }
        if cumulative > chosen {
            return Ok(index);
        }
    }
    Ok(last_positive.expect("positive sampling mass was checked above"))
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn sparse_token_counts(
    context: &[u32],
    vocab_size: usize,
    device: &Device,
) -> Result<Option<(Tensor, Tensor)>> {
    let mut counts = HashMap::<u32, f32>::with_capacity(context.len().min(vocab_size));
    for &token_id in context {
        if token_id as usize >= vocab_size {
            continue;
        }
        *counts.entry(token_id).or_insert(0.0) += 1.0;
    }
    if counts.is_empty() {
        return Ok(None);
    }
    let n_tokens = counts.len();
    let (token_ids, token_counts): (Vec<u32>, Vec<f32>) = counts.into_iter().unzip();
    Ok(Some((
        Tensor::from_vec(token_ids, n_tokens, device)?,
        Tensor::from_vec(token_counts, n_tokens, device)?,
    )))
}

impl Sampler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        temperature: Option<f64>,
        top_n_logprobs: usize,
        tokenizer: Option<Arc<Tokenizer>>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        repetition_penalty: Option<f32>,
        dry_params: Option<DrySamplingParams>,
        top_k: i64,
        top_p: f64,
        min_p: f64,
        logits_bias: HashMap<u32, f32>,
        logits_processors: Vec<Arc<dyn CustomLogitsProcessor>>,
    ) -> anyhow::Result<Self> {
        let temperature = if temperature.is_none_or(|v| v < 1e-7) {
            None
        } else {
            temperature
        };
        let dry_params = if let Some(ref tokenizer) = tokenizer {
            dry_params.map(|params| DrySamplingParamsInner::from(params, tokenizer))
        } else {
            None
        };
        let dry_params = match dry_params {
            Some(fallible) => Some(fallible?),
            None => None,
        };
        Ok(Self {
            temperature,
            top_n_logprobs,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            dry_params,
            top_k,
            top_p,
            min_p,
            logits_bias,
            logits_processors,
            #[cfg(feature = "cuda")]
            top1_cache: Arc::new(Mutex::new(None)),
            #[cfg(feature = "cuda")]
            topk_sampling_cache: Arc::new(Mutex::new(None)),
            device_bias: Arc::new(Mutex::new(None)),
        })
    }

    /// `logits_bias` as a `(1, vocab)` f32 row on `device`, added to the logits where a device sampler takes them
    /// ([`Self::resident_sampling_plan`] allows the bias); `None` without one. Made on first use and kept.
    pub fn device_logits_bias(&self, vocab: usize, device: &Device) -> Result<Option<Tensor>> {
        if self.logits_bias.is_empty() {
            return Ok(None);
        }
        let mut cached = self.device_bias.lock().expect("device bias poisoned");
        if let Some(row) = cached.as_ref()
            && row.dim(1)? == vocab
            && row.device().same_device(device)
        {
            return Ok(Some(row.clone()));
        }
        let mut dense = vec![0f32; vocab];
        for (&token, &bias) in &self.logits_bias {
            if let Some(value) = dense.get_mut(token as usize) {
                *value += bias;
            }
        }
        let row = Tensor::from_vec(dense, (1, vocab), device)?;
        *cached = Some(row.clone());
        Ok(Some(row))
    }

    pub fn is_argmax(&self) -> bool {
        self.temperature.is_none()
    }

    /// This sampler with `processor` applied after the others.
    pub fn with_logits_processor(&self, processor: Arc<dyn CustomLogitsProcessor>) -> Self {
        let mut sampler = self.clone();
        sampler.logits_processors.push(processor);
        sampler
    }

    /// Greedy over the raw logits: no temperature, penalty, DRY, bias or custom processor reshapes them first.
    pub fn is_plain_argmax(&self) -> bool {
        self.temperature.is_none()
            && self.frequency_penalty.is_none_or(|p| p == 0.0)
            && self.presence_penalty.is_none_or(|p| p == 0.0)
            && self.repetition_penalty.is_none_or(|p| p == 1.0)
            && self.dry_params.is_none()
            && self.logits_bias.is_empty()
            && self.logits_processors.is_empty()
    }

    pub fn temperature(&self) -> Option<f64> {
        self.temperature
    }

    /// How many of the likeliest tokens may be drawn, when that is limited.
    pub fn top_k(&self) -> Option<usize> {
        usize::try_from(self.top_k).ok().filter(|&k| k > 0)
    }

    pub fn top_p(&self) -> f64 {
        self.top_p
    }

    pub fn min_p(&self) -> f64 {
        self.min_p
    }

    /// The repetition, frequency and presence penalties this sampler applies, or None when all are neutral.
    pub fn cuda_penalties(&self) -> Option<CudaPenalties> {
        let penalties = CudaPenalties {
            repetition: self.repetition_penalty.unwrap_or(1.0),
            frequency: self.frequency_penalty.unwrap_or(0.0),
            presence: self.presence_penalty.unwrap_or(0.0),
        };
        (penalties.repetition != 1.0 || penalties.frequency != 0.0 || penalties.presence != 0.0)
            .then_some(penalties)
    }

    pub fn device_sampling_plan(&self, return_logprobs: bool) -> Option<DeviceSamplingPlan> {
        self.sampling_plan(return_logprobs, false, false)
    }

    // `with_penalties`: the caller applies `cuda_penalties` to the logits itself, so they do not bar a plan; likewise
    // `with_bias` and `device_logits_bias`
    fn sampling_plan(
        &self,
        return_logprobs: bool,
        with_penalties: bool,
        with_bias: bool,
    ) -> Option<DeviceSamplingPlan> {
        let has_penalties = !with_penalties && self.cuda_penalties().is_some();
        let has_dry_penalty = self
            .dry_params
            .as_ref()
            .is_some_and(|params| params.multiplier != 0.0);
        if return_logprobs
            || has_penalties
            || has_dry_penalty
            || (!with_bias && !self.logits_bias.is_empty())
            || !self.logits_processors.is_empty()
        {
            return None;
        }

        match self.temperature {
            None => Some(DeviceSamplingPlan {
                kind: DeviceSamplingKind::Greedy,
                inverse_temperature: 1.0,
                top_p: 1.0,
                min_p: 0.0,
            }),
            Some(temperature) if temperature.is_finite() && temperature > 0.0 => {
                let inverse_temperature = (1.0 / temperature) as f32;
                if !inverse_temperature.is_finite() || inverse_temperature <= 0.0 {
                    return None;
                }
                let has_top_p_filter = is_active_filter(self.top_p as f32);
                let has_min_p_filter = is_active_filter(self.min_p as f32);
                let kind = if self.top_k > 0 {
                    let k = usize::try_from(self.top_k).ok()?;
                    if k > RESIDENT_TOPK_MAX_K {
                        return None;
                    }
                    DeviceSamplingKind::TopK { k }
                } else if !(has_top_p_filter || has_min_p_filter) {
                    DeviceSamplingKind::Categorical
                } else {
                    DeviceSamplingKind::Nucleus
                };
                Some(DeviceSamplingPlan {
                    kind,
                    inverse_temperature,
                    top_p: self.top_p as f32,
                    min_p: self.min_p as f32,
                })
            }
            Some(_) => None,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_speculative_sampling_plan(
        &self,
        return_logprobs: bool,
    ) -> Option<CudaSpeculativeSamplingPlan> {
        self.speculative_plan(self.device_sampling_plan(return_logprobs)?)
    }

    /// The speculative plan of a sampler whose penalties the caller applies: the verifier penalizes its target
    /// rows, and drafts are sampled unpenalized (rejection sampling is exact for any draft distribution).
    #[cfg(feature = "cuda")]
    pub fn cuda_speculative_sampling_plan_with_penalties(
        &self,
        return_logprobs: bool,
    ) -> Option<CudaSpeculativeSamplingPlan> {
        self.speculative_plan(self.sampling_plan(return_logprobs, true, false)?)
    }

    #[cfg(feature = "cuda")]
    fn speculative_plan(&self, plan: DeviceSamplingPlan) -> Option<CudaSpeculativeSamplingPlan> {
        let top_k = match plan.kind {
            DeviceSamplingKind::Greedy => return None,
            DeviceSamplingKind::Categorical | DeviceSamplingKind::Nucleus => 0,
            DeviceSamplingKind::TopK { k } => k,
        };
        let top_p = plan.top_p;
        let min_p = plan.min_p;
        if !top_p.is_finite() || !min_p.is_finite() {
            return None;
        }
        Some(CudaSpeculativeSamplingPlan {
            inverse_temperature: plan.inverse_temperature,
            top_k,
            top_p,
            min_p,
        })
    }

    /// The plan of a device token batch, whose sampler adds [`Self::device_logits_bias`] to the logits first.
    pub fn resident_sampling_plan(&self, return_logprobs: bool) -> Option<DeviceSamplingPlan> {
        let plan = self.sampling_plan(return_logprobs, false, true)?;
        if matches!(plan.kind, DeviceSamplingKind::Categorical)
            || !plan.top_p.is_finite()
            || !plan.min_p.is_finite()
        {
            return None;
        }
        Some(plan)
    }

    pub fn draw_resident_uniform(rng: &mut Isaac64Rng) -> f32 {
        use rand::distr::Uniform;

        Uniform::new(0.0f32, 1.0f32)
            .expect("valid unit uniform distribution")
            .sample(rng)
    }

    #[cfg(feature = "cuda")]
    pub fn sample_cuda_topk_packed_row(
        &self,
        packed: &[f32],
        packed_k: usize,
        plan: DeviceSamplingPlan,
        rng: &mut Isaac64Rng,
    ) -> Result<Logprobs> {
        let expected = 2 * packed_k + 2;
        if packed.len() != expected {
            inference_tensor::bail!(
                "invalid batched CUDA top-k row length {}, expected {expected}",
                packed.len()
            );
        }
        let row_k = match plan.kind {
            DeviceSamplingKind::Greedy => 1,
            DeviceSamplingKind::TopK { k } => k.min(packed_k),
            DeviceSamplingKind::Categorical | DeviceSamplingKind::Nucleus => {
                inference_tensor::bail!("{:?} plan cannot parse CUDA top-k output", plan.kind)
            }
        };
        let top_values = &packed[..row_k];
        let top_indices = packed[packed_k..packed_k + row_k]
            .iter()
            .map(|idx| *idx as u32)
            .collect::<Vec<_>>();
        let denom = packed[2 * packed_k];
        let global_max = packed[2 * packed_k + 1];
        if denom <= 0.0 || !denom.is_finite() || !global_max.is_finite() {
            inference_tensor::bail!("invalid batched CUDA top-k softmax normalizer");
        }

        let reporting_probs = top_values
            .iter()
            .map(|value| ((*value * plan.inverse_temperature - global_max).exp()) / denom)
            .collect::<Vec<_>>();
        self.sample_cuda_topk_probabilities(
            &top_indices,
            reporting_probs,
            matches!(plan.kind, DeviceSamplingKind::Greedy) || row_k == 1,
            rng,
        )
    }

    #[cfg(feature = "cuda")]
    pub fn sample_cuda_ranked_topk_packed_row(
        &self,
        packed: &[f32],
        packed_k: usize,
        plan: DeviceSamplingPlan,
        rng: &mut Isaac64Rng,
    ) -> Result<Logprobs> {
        let expected = 2 * packed_k;
        if packed.len() != expected {
            inference_tensor::bail!(
                "invalid batched CUDA ranked top-k row length {}, expected {expected}",
                packed.len()
            );
        }
        let row_k = match plan.kind {
            DeviceSamplingKind::Greedy => 1,
            DeviceSamplingKind::TopK { k } => k.min(packed_k),
            DeviceSamplingKind::Categorical | DeviceSamplingKind::Nucleus => {
                inference_tensor::bail!(
                    "{:?} plan cannot parse CUDA ranked top-k output",
                    plan.kind
                )
            }
        };
        let top_values = &packed[..row_k];
        let top_indices = packed[packed_k..packed_k + row_k]
            .iter()
            .map(|idx| *idx as u32)
            .collect::<Vec<_>>();
        let scaled_max =
            top_values.first().copied().unwrap_or(f32::NEG_INFINITY) * plan.inverse_temperature;
        if !scaled_max.is_finite() {
            inference_tensor::bail!("invalid batched CUDA ranked top-k maximum");
        }
        let mut reporting_probs = top_values
            .iter()
            .map(|value| (*value * plan.inverse_temperature - scaled_max).exp())
            .collect::<Vec<_>>();
        let denominator = reporting_probs.iter().sum::<f32>();
        if denominator <= 0.0 || !denominator.is_finite() {
            inference_tensor::bail!("invalid batched CUDA ranked top-k normalizer");
        }
        for probability in &mut reporting_probs {
            *probability /= denominator;
        }
        self.sample_cuda_topk_probabilities(
            &top_indices,
            reporting_probs,
            matches!(plan.kind, DeviceSamplingKind::Greedy) || row_k == 1,
            rng,
        )
    }

    #[cfg(feature = "cuda")]
    fn sample_cuda_topk_probabilities(
        &self,
        top_indices: &[u32],
        reporting_probs: Vec<f32>,
        greedy: bool,
        rng: &mut Isaac64Rng,
    ) -> Result<Logprobs> {
        let selected = if greedy {
            0
        } else {
            let mut sampling_probs = reporting_probs.clone();
            if self.top_p > 0.0 && self.top_p < 1.0 {
                let cutoff = top_p_cutoff(self.top_p as f32, sampling_probs.iter().copied());
                let mut cumsum = 0.0f32;
                for prob in &mut sampling_probs {
                    if cumsum >= cutoff {
                        *prob = 0.0;
                    } else {
                        cumsum += *prob;
                    }
                }
            }
            if self.min_p > 0.0 && self.min_p < 1.0 {
                let threshold = sampling_probs.first().copied().unwrap_or(0.0) * self.min_p as f32;
                for prob in &mut sampling_probs {
                    if threshold >= *prob {
                        *prob = 0.0;
                    }
                }
            }
            WeightedIndex::new(&sampling_probs)
                .map_err(|err| {
                    Error::Msg(format!(
                        "Failed to construct CUDA top-k multinomial sampler: {err}"
                    ))
                })?
                .sample(rng)
        };
        let next_token = top_indices[selected];

        Ok(Logprobs {
            token: next_token,
            logprob: reporting_probs[selected].ln(),
            top_logprobs: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn sample_cuda_categorical_row(&self, packed: &[f32]) -> Result<Logprobs> {
        if packed.len() != crate::ops::CUDA_CATEGORICAL_PACKED_WIDTH {
            inference_tensor::bail!(
                "invalid batched CUDA categorical row length {}, expected {}",
                packed.len(),
                crate::ops::CUDA_CATEGORICAL_PACKED_WIDTH
            );
        }
        let token = packed[0];
        let logprob = packed[1];
        if !token.is_finite() || token < 0.0 || token.fract() != 0.0 || !logprob.is_finite() {
            inference_tensor::bail!("invalid batched CUDA categorical output");
        }
        let next_token = token as u32;
        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn sample_cuda_top1_row(&self, packed: &[f32]) -> Result<Logprobs> {
        if packed.len() != crate::ops::CUDA_TOP1_PACKED_WIDTH {
            inference_tensor::bail!(
                "invalid batched CUDA top-1 row length {}, expected {}",
                packed.len(),
                crate::ops::CUDA_TOP1_PACKED_WIDTH
            );
        }
        Ok(Logprobs {
            token: Self::cuda_top1_token([packed[0], packed[1]])?,
            logprob: 0.0,
            top_logprobs: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn sample_cuda_top1_batch(&self, logits: &Tensor) -> Result<Vec<[f32; 2]>> {
        self.submit_cuda_top1_batch(logits, true)?
            .complete()?
            .packed
            .ok_or_else(|| {
                inference_tensor::Error::Msg("missing CUDA top-1 packed output".to_string())
            })
    }

    #[cfg(feature = "cuda")]
    fn submit_cuda_top1_batch(
        &self,
        logits: &Tensor,
        packed: bool,
    ) -> Result<CudaTop1BatchSubmission> {
        let submission = {
            let mut cache = self.top1_cache.lock().unwrap();
            if packed {
                crate::ops::cuda_top1_logits_submit_batched_packed(logits, &mut cache)?
            } else {
                crate::ops::cuda_top1_logits_submit_batched(logits, &mut cache)?
            }
        };
        Ok(CudaTop1BatchSubmission {
            cache: self.top1_cache.clone(),
            submission: Some(submission),
        })
    }

    #[cfg(feature = "cuda")]
    pub fn submit_cuda_top1_batch_owned(&self, logits: &Tensor) -> Result<CudaTop1BatchSubmission> {
        self.submit_cuda_top1_batch(logits, false)
    }

    #[cfg(feature = "cuda")]
    pub fn submit_cuda_top1_batch_into(
        &self,
        logits: &Tensor,
        token_ids_dst: &Tensor,
    ) -> Result<CudaTop1BatchSubmission> {
        let submission = {
            let mut cache = self.top1_cache.lock().unwrap();
            crate::ops::cuda_top1_logits_submit_batched_into(logits, token_ids_dst, &mut cache)?
        };
        Ok(CudaTop1BatchSubmission {
            cache: self.top1_cache.clone(),
            submission: Some(submission),
        })
    }

    #[cfg(feature = "cuda")]
    pub fn submit_cuda_topk_batch_owned(
        &self,
        logits: &Tensor,
        params: &[crate::ops::CudaTopKSamplingParams],
    ) -> Result<CudaTopKBatchSubmission> {
        let submission = {
            let mut cache = self.topk_sampling_cache.lock().unwrap();
            crate::ops::cuda_topk_sampling_submit_batched(logits, params, &mut cache)?
        };
        Ok(CudaTopKBatchSubmission {
            cache: self.topk_sampling_cache.clone(),
            submission: Some(submission),
        })
    }

    #[cfg(feature = "cuda")]
    pub fn submit_cuda_topk_batch_into(
        &self,
        logits: &Tensor,
        token_ids_dst: &Tensor,
        params: &[crate::ops::CudaTopKSamplingParams],
    ) -> Result<CudaTopKBatchSubmission> {
        let submission = {
            let mut cache = self.topk_sampling_cache.lock().unwrap();
            crate::ops::cuda_topk_sampling_submit_batched_into(
                logits,
                token_ids_dst,
                params,
                &mut cache,
            )?
        };
        Ok(CudaTopKBatchSubmission {
            cache: self.topk_sampling_cache.clone(),
            submission: Some(submission),
        })
    }

    fn get_top_logprobs(&self, probs: &[f32]) -> Result<Vec<TopLogprob>> {
        let k = self.top_n_logprobs.min(probs.len());
        if k == 0 {
            return Ok(Vec::new());
        }

        // Use partial sort helper (doesn't modify probs since we pass a copy)
        let mut probs_copy = probs.to_vec();
        let top_k = partial_sort_top_k(&mut probs_copy, k, false);

        Ok(top_k
            .into_iter()
            .map(|(token, prob)| TopLogprob {
                token,
                logprob: prob.ln(),
            })
            .collect())
    }

    fn sample_argmax(&self, logits: Tensor, return_logprobs: bool) -> Result<Logprobs> {
        let values = logits.to_vec1::<f32>()?;
        let next_token = argmax_f32(&values)?;
        let (logprob, top_logprobs) = if return_logprobs || !logits.device().is_cpu() {
            let probs = inference_tensor::nn::ops::softmax_last_dim(&logits)?.to_vec1::<f32>()?;
            let top = return_logprobs
                .then(|| self.get_top_logprobs(&probs))
                .transpose()?;
            (probs[next_token as usize].ln(), top)
        } else {
            // on the CPU one pass replaces the softmax: the argmax is the max, so its log-softmax is minus the log of
            // the shifted exponentials' sum
            let max = values[next_token as usize];
            let sum: f32 = values.iter().map(|&v| (v - max).exp()).sum();
            (-sum.ln(), None)
        };

        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs,
        })
    }

    fn sample_speculative_top_kp_min_p(
        &self,
        logits: Tensor,
        return_logprobs: bool,
        top_k: i64,
        top_p: f32,
        min_p: f32,
    ) -> Result<Logprobs> {
        let mut probs: Vec<f32> = logits.to_vec1()?;
        let reporting_probs = probs.clone();

        // the top-k candidates, most likely first, the rest zeroed; top-p (nucleus) then keeps the smallest prefix
        // that reaches the cutoff
        let (idx_probs, cutoff) = kp_candidates(&mut probs, top_k, top_p);
        let mut cumsum = 0.;
        for (index, prob) in &idx_probs {
            if cumsum >= cutoff {
                probs[*index as usize] = 0.0;
            } else {
                cumsum += prob;
            }
        }

        // Get max_p from first sorted element
        let max_p = idx_probs.first().map(|(_, p)| *p).unwrap_or(0.0);

        // MIN P
        // min-p sampling samples from the tokens whose prob are greater than
        // (max prob of token in dist) * min_p

        // Clamp smaller probabilities to zero.
        let min_p_threshold = max_p * min_p;
        for (index, prob) in &idx_probs {
            if min_p_threshold >= *prob {
                probs[*index as usize] = 0.0;
            }
        }

        // Find argmax directly on the Vec (O(n) scan, no Tensor creation)
        let next_token = argmax_f32(&probs)?;
        let logprob = reporting_probs[next_token as usize].ln();

        let top_logprobs = if return_logprobs {
            Some(self.get_top_logprobs(&reporting_probs)?)
        } else {
            None
        };

        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs,
        })
    }

    fn sample_multinomial(
        &self,
        sampling_probs: &[f32],
        reporting_probs: &[f32],
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        let distr = match WeightedIndex::new(sampling_probs) {
            Ok(distr) => distr,
            Err(e) => {
                if let Some((idx, prob)) = sampling_probs
                    .iter()
                    .enumerate()
                    .find(|(_, prob)| !prob.is_finite() || **prob < 0.0)
                {
                    return Err(Error::Msg(format!(
                        "Invalid sampling probability at index {idx}: {prob}. The model likely produced NaN/Inf logits."
                    )));
                }

                let positive_weight_sum: f64 = sampling_probs
                    .iter()
                    .copied()
                    .filter(|prob| prob.is_finite() && *prob > 0.0)
                    .map(f64::from)
                    .sum();

                if positive_weight_sum == 0.0 {
                    return Err(Error::Msg(
                        "All sampling probabilities are zero after filtering (top-k/top-p/min-p)."
                            .to_string(),
                    ));
                }

                return Err(Error::Msg(format!(
                    "Failed to construct multinomial sampler: {e}"
                )));
            }
        };

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let next_token = distr.sample(&mut mut_ref_rng); // "Find the first item which has a weight *higher* than the chosen weight."
        let logprob = reporting_probs[next_token].ln();

        let top_logprobs = if return_logprobs {
            Some(self.get_top_logprobs(reporting_probs)?)
        } else {
            None
        };

        Ok(Logprobs {
            token: next_token as u32,
            logprob,
            top_logprobs,
        })
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn can_sample_topk_on_device(
        &self,
        return_logprobs: bool,
        sample_speculative: bool,
        multiple_sequences: bool,
        supports_logits_bias: bool,
    ) -> bool {
        const MAX_DEVICE_TOP_K: i64 = 128;

        !return_logprobs
            && !sample_speculative
            && !multiple_sequences
            && self.temperature.is_some()
            && self.top_k > 0
            && self.top_k <= MAX_DEVICE_TOP_K
            && (supports_logits_bias || self.logits_bias.is_empty())
            && self.logits_processors.is_empty()
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier == 0.0)
    }

    // a row the device's ranked top-K serves: a temperature, nothing reshaping the logits, and a top-k within K or a
    // top-p or min-p that may cut inside it
    fn can_rank_on_vulkan(&self, logits: &Tensor) -> bool {
        let filters = if self.top_k > 0 {
            self.top_k as usize <= inference_tensor::vulkan::RANKED_TOP_K
        } else {
            (self.top_p > 0.0 && self.top_p < 1.0) || (self.min_p > 0.0 && self.min_p < 1.0)
        };
        logits.device().is_vulkan()
            && self.temperature.is_some_and(|t| t > 0.0)
            && filters
            && self.logits_processors.is_empty()
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier == 0.0)
            && logits.elem_count() >= inference_tensor::vulkan::RANKED_TOP_K
    }

    // the CUDA counterpart of `can_rank_on_vulkan`, for a row with no penalties or bias (they reshape the logits the
    // ranking reads)
    #[cfg(feature = "cuda")]
    fn can_rank_on_cuda(&self, logits: &Tensor) -> bool {
        let vocab = logits.elem_count();
        let Some(max_k) = crate::ops::cuda_topk_ranked_packed_max_k(vocab) else {
            return false;
        };
        let filters = if self.top_k > 0 {
            self.top_k as usize <= max_k
        } else {
            (self.top_p > 0.0 && self.top_p < 1.0) || (self.min_p > 0.0 && self.min_p < 1.0)
        };
        logits.device().is_cuda()
            && self.temperature.is_some_and(|t| t > 0.0)
            && filters
            && self.logits_processors.is_empty()
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier == 0.0)
            && !self.needs_penalties()
            && self.logits_bias.is_empty()
    }

    // a CUDA row's ranked top-K and full-vocabulary normalizer from the device, filtered here; `None` where the filters
    // reach past it
    #[cfg(feature = "cuda")]
    fn cuda_ranked_support(&self, logits: &Tensor) -> Result<Option<RankedSupport>> {
        let temperature = self.temperature.unwrap_or(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let inv_temperature = (1.0 / temperature) as f32;
        let row = logits
            .flatten_all()?
            .to_dtype(inference_tensor::DType::F32)?;
        let vocab = row.dim(0)?;
        let Some(k) = crate::ops::cuda_topk_ranked_packed_max_k(vocab) else {
            return Ok(None);
        };
        let inverse_temperatures = Tensor::new(&[inv_temperature], row.device())?;
        let packed = crate::ops::cuda_topk_logits_f32_packed_batched(
            &row.reshape((1, vocab))?,
            k,
            &inverse_temperatures,
        )?
        .packed
        .flatten_all()?
        .to_vec1::<f32>()?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(ranked_support(
            &packed,
            inv_temperature,
            self.top_k,
            self.top_p as f32,
            self.min_p as f32,
        ))
    }

    // a vocabulary row's ranked top-K from the device, filtered here; `None` where the filters reach past it
    fn vulkan_ranked_support(
        &self,
        logits: &Tensor,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<Option<RankedSupport>> {
        let temperature = self.temperature.unwrap_or(1.0);
        let row = logits.flatten_all()?;
        let vocab = row.dim(0)?;
        let row = self.penalized_on_vulkan(&row.reshape((1, vocab))?, context, &[], prompt_len)?;
        let packed = inference_tensor::vulkan::ranked_top_k(&row, temperature)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(ranked_support(
            &packed,
            (1.0 / temperature) as f32,
            self.top_k,
            self.top_p as f32,
            self.min_p as f32,
        ))
    }

    /// Whether Vulkan's ranked draw serves this sampler's drafts wholly on the device: the ranked path with nothing it
    /// would have to read back (penalties and bias count the drafts the host does not see).
    pub fn can_draw_on_vulkan(&self, logits: &Tensor) -> bool {
        logits.device().is_vulkan()
            && self.temperature.is_some()
            && self.can_rank_on_vulkan(logits)
            && !self.needs_penalties()
            && self.logits_bias.is_empty()
    }

    /// The ranked draw's params for one row at `uniform` ([`inference_tensor::vulkan::RANKED_DRAW_PARAM_WORDS`]).
    pub fn ranked_draw_params(&self, uniform: f32) -> [u32; 5] {
        let temperature = self.temperature.unwrap_or(1.0);
        [
            ((1.0 / temperature) as f32).to_bits(),
            u32::try_from(self.top_k.max(0)).unwrap_or(u32::MAX),
            (self.top_p as f32).to_bits(),
            (self.min_p as f32).to_bits(),
            uniform.to_bits(),
        ]
    }

    /// The temperature a ranked draw ranks at.
    pub fn ranked_temperature(&self) -> f64 {
        self.temperature.unwrap_or(1.0)
    }

    /// A draft token drawn from `logits`' ranked top-K on Vulkan, with the normalized support it was drawn from (the
    /// verifier's proposal distribution); `None` where the ranked path does not serve this row.
    pub fn sample_ranked_draft(
        &self,
        logits: &Tensor,
        context: &[u32],
        prompt_len: usize,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Option<(u32, RankedProbs)>> {
        if !logits.device().is_vulkan() || !self.can_rank_on_vulkan(logits) {
            return Ok(None);
        }
        let Some(support) = self.vulkan_ranked_support(logits, context, prompt_len)? else {
            return Ok(None);
        };
        let total: f32 = support.sampling.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return Ok(None);
        }
        let distr = WeightedIndex::new(&support.sampling).map_err(|e| {
            Error::Msg(format!("Failed to construct the ranked draft sampler: {e}"))
        })?;
        let selected = distr.sample(&mut *rng.lock().expect("could not lock rng mutex"));
        Ok(Some((
            support.tokens[selected],
            RankedProbs {
                tokens: support.tokens,
                sampling: support.sampling.iter().map(|p| p / total).collect(),
                reporting: support.reporting,
            },
        )))
    }

    /// Every row of `logits` (`(.., rows, vocab)`) ranked on Vulkan in one dispatch and read back once, where this
    /// sampler's filters keep each row within its top-K; `None` otherwise, for the row-by-row path. Row `i` is
    /// penalized over `context` and the `drafts` before it, as the CPU's verifier sees it once those are accepted.
    pub fn ranked_speculative_rows(
        &self,
        logits: &Tensor,
        context: &[u32],
        drafts: &[u32],
        prompt_len: usize,
    ) -> Result<Option<Vec<RankedProbs>>> {
        if !self.can_rank_on_vulkan(logits) {
            return Ok(None);
        }
        let vocab = logits.dim(inference_tensor::D::Minus1)?;
        let rows = logits.elem_count() / vocab;
        let temperature = self.temperature.unwrap_or(1.0);
        let logits =
            self.penalized_on_vulkan(&logits.reshape((rows, vocab))?, context, drafts, prompt_len)?;
        let _rb = inference_tensor::vulkan::readback_span("verify_ranked_top_k");
        let packed =
            inference_tensor::vulkan::ranked_top_k(&logits, temperature)?.to_vec2::<f32>()?;
        let inv_temperature = (1.0 / temperature) as f32;
        let mut ranked = Vec::with_capacity(rows);
        for row in &packed {
            let Some(support) = ranked_support(
                row,
                inv_temperature,
                self.top_k,
                self.top_p as f32,
                self.min_p as f32,
            ) else {
                return Ok(None);
            };
            let total: f32 = support.sampling.iter().sum();
            if !(total > 0.0 && total.is_finite()) {
                return Ok(None);
            }
            ranked.push(RankedProbs {
                tokens: support.tokens,
                sampling: support.sampling.iter().map(|p| p / total).collect(),
                reporting: support.reporting,
            });
        }
        Ok(Some(ranked))
    }

    // `(rows, vocab)` logits with this sampler's penalties and bias on the device, row `i` over `context` and the
    // first `i` of `drafts` (the CPU's rule: frequency and presence count generated tokens, repetition every one)
    fn penalized_on_vulkan(
        &self,
        logits: &Tensor,
        context: &[u32],
        drafts: &[u32],
        prompt_len: usize,
    ) -> Result<Tensor> {
        if !self.needs_penalties() && self.logits_bias.is_empty() {
            return Ok(logits.clone());
        }
        let penalized = self.frequency_penalty.is_some()
            || self.presence_penalty.is_some()
            || self.repetition_penalty.is_some();
        let (rows, vocab) = logits.dims2()?;
        // a token's generated count and whether it was seen at all
        let add = |seen: &mut HashMap<u32, (u32, bool)>, at: usize, token: u32| {
            if penalized && (token as usize) < vocab {
                let entry = seen.entry(token).or_default();
                entry.1 = true;
                entry.0 += u32::from(at >= prompt_len);
            }
        };
        let mut seen = HashMap::new();
        for (at, &token) in context.iter().enumerate() {
            add(&mut seen, at, token);
        }
        let mut entries = Vec::new();
        for row in 0..rows {
            let mut row_seen = seen.clone();
            for (k, &token) in drafts.iter().take(row).enumerate() {
                add(&mut row_seen, context.len() + k, token);
            }
            for &token in self.logits_bias.keys() {
                if (token as usize) < vocab {
                    row_seen.entry(token).or_default();
                }
            }
            for (token, (count, was_seen)) in row_seen {
                let bias = self.logits_bias.get(&token).copied().unwrap_or(0.0);
                entries.push([
                    (row as u32) << 1 | u32::from(was_seen),
                    token,
                    count,
                    bias.to_bits(),
                ]);
            }
        }
        inference_tensor::vulkan::penalize(
            logits,
            &entries,
            self.frequency_penalty.unwrap_or(0.0),
            self.presence_penalty.unwrap_or(0.0),
            self.repetition_penalty.unwrap_or(1.0),
        )
    }

    /// Whether a draw depends on the tokens before it; [`Self::sample`] takes an empty context otherwise.
    pub fn reads_context(&self) -> bool {
        self.needs_penalties()
            || !self.logits_processors.is_empty()
            || self
                .dry_params
                .as_ref()
                .is_some_and(|params| params.multiplier != 0.0)
    }

    fn needs_penalties(&self) -> bool {
        self.frequency_penalty.is_some_and(|p| p != 0.0)
            || self.presence_penalty.is_some_and(|p| p != 0.0)
            || self.repetition_penalty.is_some_and(|p| p != 1.0)
    }

    fn can_sample_greedy_on_device(
        &self,
        return_logprobs: bool,
        sample_speculative: bool,
        multiple_sequences: bool,
    ) -> bool {
        !return_logprobs
            && !sample_speculative
            && !multiple_sequences
            && self.temperature.is_none()
            && self.logits_processors.is_empty()
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier == 0.0)
    }

    #[cfg(feature = "cuda")]
    fn apply_device_sparse_penalties_if_needed(
        &self,
        logits: Tensor,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<Tensor> {
        let frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);
        let repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        let needs_penalty =
            frequency_penalty != 0.0 || presence_penalty != 0.0 || repetition_penalty != 1.0;

        if !needs_penalty {
            return Ok(logits);
        }
        if context.is_empty() {
            inference_tensor::bail!("Penalty context is empty, this should not happen.");
        }

        let vocab_size = logits.elem_count();
        let mut logits = logits;
        if (frequency_penalty != 0.0 || presence_penalty != 0.0)
            && let Some((token_ids, token_counts)) = sparse_token_counts(
                &context[prompt_len.min(context.len())..],
                vocab_size,
                logits.device(),
            )?
        {
            logits = crate::ops::cuda_apply_sparse_penalties_f32(
                &logits,
                &token_ids,
                &token_counts,
                frequency_penalty,
                presence_penalty,
                1.0,
            )?;
        }
        if repetition_penalty != 1.0
            && let Some((token_ids, token_counts)) =
                sparse_token_counts(context, vocab_size, logits.device())?
        {
            logits = crate::ops::cuda_apply_sparse_penalties_f32(
                &logits,
                &token_ids,
                &token_counts,
                0.0,
                0.0,
                repetition_penalty,
            )?;
        }
        Ok(logits)
    }

    #[cfg(feature = "cuda")]
    fn apply_device_logits_bias_if_needed(&self, logits: Tensor) -> Result<Tensor> {
        if self.logits_bias.is_empty() {
            return Ok(logits);
        }

        let vocab_size = logits.elem_count();
        let mut token_ids = Vec::with_capacity(self.logits_bias.len());
        let mut biases = Vec::with_capacity(self.logits_bias.len());
        for (&token_id, &bias) in &self.logits_bias {
            if token_id as usize >= vocab_size || bias == 0.0 {
                continue;
            }
            token_ids.push(token_id);
            biases.push(bias);
        }
        if token_ids.is_empty() {
            return Ok(logits);
        }

        let n_tokens = token_ids.len();
        let device = logits.device();
        let token_ids = Tensor::from_vec(token_ids, n_tokens, device)?;
        let biases = Tensor::from_vec(biases, n_tokens, device)?;
        crate::ops::cuda_apply_sparse_logits_bias_f32(&logits, &token_ids, &biases)
    }

    #[cfg(feature = "cuda")]
    fn sample_topk_on_device(
        &self,
        logits: Tensor,
        temperature: f64,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        if self.top_k == 1 {
            let packed = {
                let mut cache = self.top1_cache.lock().unwrap();
                crate::ops::cuda_top1_logits_f32_cached(&logits, &mut cache)?
            };
            return self.sample_cuda_top1_row(&packed);
        }

        let topk =
            crate::ops::cuda_topk_logits_f32_packed(&logits, self.top_k as usize, temperature)?;
        let packed = topk.packed.to_vec1::<f32>()?;
        let k = topk.k;
        if packed.len() != 2 * k + 2 {
            inference_tensor::bail!(
                "invalid CUDA top-k packed output length {}, expected {}",
                packed.len(),
                2 * k + 2
            );
        }
        let top_values = &packed[..k];
        let top_indices = packed[k..2 * k]
            .iter()
            .map(|idx| *idx as u32)
            .collect::<Vec<_>>();
        let softmax_info = &packed[2 * k..2 * k + 2];

        let denom = softmax_info[0];
        let global_max = softmax_info[1];
        if denom <= 0.0 || !denom.is_finite() || !global_max.is_finite() {
            inference_tensor::bail!("invalid CUDA top-k softmax normalizer");
        }

        let inv_temperature = (1.0 / temperature) as f32;
        let reporting_probs = top_values
            .iter()
            .map(|value| ((*value * inv_temperature - global_max).exp()) / denom)
            .collect::<Vec<_>>();
        let mut probs = reporting_probs.clone();

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let cutoff = top_p_cutoff(self.top_p as f32, probs.iter().copied());
            let mut cumsum = 0.0f32;
            for prob in &mut probs {
                if cumsum >= cutoff {
                    *prob = 0.0;
                } else {
                    cumsum += *prob;
                }
            }
        }

        if self.min_p > 0.0 && self.min_p < 1.0 {
            let max_p = probs.first().copied().unwrap_or(0.0);
            let min_p_threshold = max_p * self.min_p as f32;
            for prob in &mut probs {
                if min_p_threshold >= *prob {
                    *prob = 0.0;
                }
            }
        }

        let distr = match WeightedIndex::new(&probs) {
            Ok(distr) => distr,
            Err(e) => {
                let positive_weight_sum: f64 = probs
                    .iter()
                    .copied()
                    .filter(|prob| prob.is_finite() && *prob > 0.0)
                    .map(f64::from)
                    .sum();
                if positive_weight_sum == 0.0 {
                    return Err(Error::Msg(
                        "All sampling probabilities are zero after CUDA top-k filtering."
                            .to_string(),
                    ));
                }

                return Err(Error::Msg(format!(
                    "Failed to construct CUDA top-k multinomial sampler: {e}"
                )));
            }
        };

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let selected = distr.sample(&mut mut_ref_rng);
        let next_token = top_indices[selected];
        let logprob = reporting_probs[selected].ln();

        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs: None,
        })
    }

    #[cfg(feature = "cuda")]
    fn sample_greedy_on_device(&self, logits: Tensor) -> Result<Logprobs> {
        let packed = {
            let mut cache = self.top1_cache.lock().unwrap();
            crate::ops::cuda_top1_logits_f32_cached(&logits, &mut cache)?
        };
        self.sample_cuda_top1_row(&packed)
    }

    #[cfg(feature = "cuda")]
    fn cuda_top1_token(packed: [f32; 2]) -> Result<u32> {
        if !packed[0].is_finite()
            || !packed[1].is_finite()
            || packed[1] < 0.0
            || packed[1].fract() != 0.0
        {
            inference_tensor::bail!(
                "invalid CUDA top-1 output: max_logit={} argmax={}",
                packed[0],
                packed[1]
            );
        }
        Ok(packed[1] as u32)
    }

    #[cfg(feature = "metal")]
    fn apply_device_sparse_penalties_if_needed_metal(
        &self,
        logits: Tensor,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<Tensor> {
        let frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);
        let repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        let needs_penalty = frequency_penalty.abs() > f32::EPSILON
            || presence_penalty.abs() > f32::EPSILON
            || (repetition_penalty - 1.0).abs() > f32::EPSILON;
        if !needs_penalty || context.is_empty() {
            return Ok(logits);
        }
        let vocab_size = logits.elem_count();
        let mut logits = logits;
        if (frequency_penalty.abs() > f32::EPSILON || presence_penalty.abs() > f32::EPSILON)
            && let Some((token_ids, token_counts)) = sparse_token_counts(
                &context[prompt_len.min(context.len())..],
                vocab_size,
                logits.device(),
            )?
        {
            logits = crate::ops::metal_apply_sparse_penalties(
                &logits,
                &token_ids,
                &token_counts,
                frequency_penalty,
                presence_penalty,
                1.0,
            )?;
        }
        if (repetition_penalty - 1.0).abs() > f32::EPSILON
            && let Some((token_ids, token_counts)) =
                sparse_token_counts(context, vocab_size, logits.device())?
        {
            logits = crate::ops::metal_apply_sparse_penalties(
                &logits,
                &token_ids,
                &token_counts,
                0.0,
                0.0,
                repetition_penalty,
            )?;
        }
        Ok(logits)
    }

    #[cfg(feature = "metal")]
    fn sample_topk_on_device_metal(
        &self,
        logits: Tensor,
        temperature: f64,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        let topk = crate::ops::metal_topk_logits_packed(&logits, self.top_k as usize, temperature)?;
        let packed = topk.packed.to_vec1::<f32>()?;
        let k = topk.k;
        if packed.len() != 2 * k + 2 {
            inference_tensor::bail!(
                "invalid Metal top-k packed output length {}, expected {}",
                packed.len(),
                2 * k + 2
            );
        }
        let top_values = &packed[..k];
        let top_indices = packed[k..2 * k]
            .iter()
            .map(|idx| *idx as u32)
            .collect::<Vec<_>>();
        let softmax_info = &packed[2 * k..2 * k + 2];
        let denom = softmax_info[0];
        let global_max = softmax_info[1];
        if denom <= 0.0 || !denom.is_finite() || !global_max.is_finite() {
            inference_tensor::bail!("invalid Metal top-k softmax normalizer");
        }

        let inv_temperature = (1.0 / temperature) as f32;
        let mut probs = top_values
            .iter()
            .map(|value| ((*value * inv_temperature - global_max).exp()) / denom)
            .collect::<Vec<_>>();

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let cutoff = top_p_cutoff(self.top_p as f32, probs.iter().copied());
            let mut cumsum = 0.0f32;
            for prob in &mut probs {
                if cumsum >= cutoff {
                    *prob = 0.0;
                } else {
                    cumsum += *prob;
                }
            }
        }
        if self.min_p > 0.0 && self.min_p < 1.0 {
            let max_p = probs.first().copied().unwrap_or(0.0);
            let min_p_threshold = max_p * self.min_p as f32;
            for prob in &mut probs {
                if min_p_threshold >= *prob {
                    *prob = 0.0;
                }
            }
        }

        let distr = match WeightedIndex::new(&probs) {
            Ok(distr) => distr,
            Err(e) => {
                let positive_weight_sum: f64 = probs
                    .iter()
                    .copied()
                    .filter(|prob| prob.is_finite() && *prob > 0.0)
                    .map(f64::from)
                    .sum();
                if positive_weight_sum == 0.0 {
                    return Err(Error::Msg(
                        "All sampling probabilities are zero after Metal top-k filtering."
                            .to_string(),
                    ));
                }
                return Err(Error::Msg(format!(
                    "Failed to construct Metal top-k multinomial sampler: {e}"
                )));
            }
        };

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let selected = distr.sample(&mut mut_ref_rng);
        let next_token = top_indices[selected];
        let logprob = probs[selected].ln();
        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs: None,
        })
    }

    fn filter_top_kp_min_p(&self, probs: &mut [f32]) {
        #[allow(clippy::cast_possible_truncation)]
        let (idx_probs, cutoff) = kp_candidates(probs, self.top_k, self.top_p as f32);

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cumsum = 0.0f32;
            for (index, prob) in &idx_probs {
                if cumsum >= cutoff {
                    probs[*index as usize] = 0.0;
                } else {
                    cumsum += prob;
                }
            }
        }

        if self.min_p <= 0.0 || self.min_p >= 1.0 {
            return;
        }

        let max_p = idx_probs.first().map(|(_, p)| *p).unwrap_or(0.0);
        let min_p_threshold = max_p * self.min_p as f32;
        for (index, prob) in &idx_probs {
            if min_p_threshold >= *prob {
                probs[*index as usize] = 0.0;
            }
        }
    }

    fn normalize_probs(probs: &mut [f32]) -> Result<()> {
        let sum: f32 = probs
            .iter()
            .copied()
            .filter(|prob| prob.is_finite() && *prob > 0.0)
            .sum();
        if sum <= 0.0 {
            inference_tensor::bail!("all probabilities are zero in speculative sampling");
        }
        for prob in probs.iter_mut() {
            if prob.is_finite() && *prob > 0.0 {
                *prob /= sum;
            } else {
                *prob = 0.0;
            }
        }
        Ok(())
    }

    pub fn speculative_target_probs(
        &self,
        logits: Tensor,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<SpeculativeProbs> {
        self.speculative_probs(logits, context, prompt_len)
    }

    pub fn speculative_candidate_probs(
        &self,
        logits: Tensor,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<Vec<f32>> {
        Ok(self
            .speculative_probs(logits, context, prompt_len)?
            .sampling)
    }

    fn speculative_probs(
        &self,
        logits: Tensor,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<SpeculativeProbs> {
        if self.can_rank_on_vulkan(&logits)
            && let Some(support) = self.vulkan_ranked_support(&logits, context, prompt_len)?
        {
            let vocab = logits.elem_count();
            let (mut sampling, mut reporting) = (vec![0.0; vocab], vec![0.0; vocab]);
            for (i, &token) in support.tokens.iter().enumerate() {
                sampling[token as usize] = support.sampling[i];
                reporting[token as usize] = support.reporting[i];
            }
            Self::normalize_probs(&mut sampling)?;
            return Ok(SpeculativeProbs {
                sampling,
                reporting,
            });
        }
        let logits = logits.to_vec1()?;
        let mut logits = self.apply_penalties(logits, context, prompt_len)?;
        for processor in &self.logits_processors {
            logits = processor.apply(&logits, context)?;
        }

        let greedy_token = match self.temperature {
            None => Some(argmax_f32(&logits.to_vec1::<f32>()?)?),
            Some(_) => None,
        };
        let reporting = match self.temperature {
            None => inference_tensor::nn::ops::softmax_last_dim(&logits)?.to_vec1::<f32>()?,
            Some(temperature) => {
                let logits = (&logits / temperature)?;
                inference_tensor::nn::ops::softmax_last_dim(&logits)?.to_vec1::<f32>()?
            }
        };
        // top-1 keeps only the most likely token (the lowest index among ties), as greedy does
        let greedy_token = match greedy_token {
            None if self.top_k == 1 => Some(argmax_f32(&reporting)?),
            token => token,
        };
        // a one-hot row passes the filters and normalization unchanged
        let sampling = match greedy_token {
            Some(token) => {
                let mut sampling = vec![0.0; reporting.len()];
                sampling[token as usize] = 1.0;
                sampling
            }
            None => {
                let mut sampling = reporting.clone();
                self.filter_top_kp_min_p(&mut sampling);
                Self::normalize_probs(&mut sampling)?;
                sampling
            }
        };
        Ok(SpeculativeProbs {
            sampling,
            reporting,
        })
    }

    pub fn logprobs_from_probs(
        &self,
        token: u32,
        probs: &[f32],
        return_logprobs: bool,
    ) -> Result<Logprobs> {
        let prob = probs.get(token as usize).copied().unwrap_or(0.0);
        let logprob = if prob > 0.0 {
            prob.ln()
        } else {
            f32::NEG_INFINITY
        };
        let top_logprobs = if return_logprobs {
            Some(self.get_top_logprobs(probs)?)
        } else {
            None
        };
        Ok(Logprobs {
            token,
            logprob,
            top_logprobs,
        })
    }

    pub fn sample_from_probs(
        &self,
        sampling_probs: &[f32],
        reporting_probs: &[f32],
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        self.sample_multinomial(sampling_probs, reporting_probs, return_logprobs, rng)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_top_kp_min_p(
        &self,
        reporting_probs: &[f32],
        top_k: i64,
        top_p: f32,
        min_p: f32,
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        if top_k <= 0 && !(top_p > 0.0 && top_p < 1.0) && !(min_p > 0.0 && min_p < 1.0) {
            return self.sample_multinomial(reporting_probs, reporting_probs, return_logprobs, rng);
        }
        // top-1 keeps only the most likely token (the lowest index among ties), which top-p and min-p never drop
        if top_k == 1 {
            return self.logprobs_from_probs(
                argmax_f32(reporting_probs)?,
                reporting_probs,
                return_logprobs,
            );
        }
        let mut sampling_probs = reporting_probs.to_vec();
        let (idx_probs, cutoff) = kp_candidates(&mut sampling_probs, top_k, top_p);

        if top_p > 0.0 && top_p < 1.0 {
            let mut cumsum = 0.;
            for (index, prob) in &idx_probs {
                if cumsum >= cutoff {
                    sampling_probs[*index as usize] = 0.0;
                } else {
                    cumsum += prob;
                }
            }
        }

        if min_p > 0.0 && min_p < 1.0 {
            // min-p keeps the tokens more likely than (the most likely one's probability) * min_p
            let max_p = idx_probs.first().map(|(_, p)| *p).unwrap_or(0.0);
            let min_p_threshold = max_p * min_p;
            for (index, prob) in &idx_probs {
                if min_p_threshold >= *prob {
                    sampling_probs[*index as usize] = 0.0;
                }
            }
        }
        if idx_probs.len() == sampling_probs.len() {
            return self.sample_multinomial(&sampling_probs, reporting_probs, return_logprobs, rng);
        }
        self.sample_candidates(
            &sampling_probs,
            &idx_probs,
            reporting_probs,
            return_logprobs,
            rng,
        )
    }

    /// One multinomial draw over the candidates `sampling_probs` keeps (every other entry is zero): the same weights in
    /// the same token order as a draw over the whole vocabulary, so the same rng draw picks the same token.
    fn sample_candidates(
        &self,
        sampling_probs: &[f32],
        candidates: &[(u32, f32)],
        reporting_probs: &[f32],
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        let mut tokens: Vec<u32> = candidates
            .iter()
            .map(|(index, _)| *index)
            .filter(|index| sampling_probs[*index as usize] > 0.0)
            .collect();
        tokens.sort_unstable();
        let weights: Vec<f32> = tokens
            .iter()
            .map(|index| sampling_probs[*index as usize])
            .collect();
        let distr = WeightedIndex::new(&weights)
            .map_err(|e| Error::Msg(format!("Failed to construct multinomial sampler: {e}")))?;
        let next_token = {
            let mut rng = rng.lock().expect("could not lock rng mutex");
            tokens[distr.sample(&mut *rng)]
        };
        self.logprobs_from_probs(next_token, reporting_probs, return_logprobs)
    }

    fn apply_penalties(
        &self,
        mut logits: Vec<f32>,
        context: &[u32],
        prompt_len: usize,
    ) -> Result<Tensor> {
        if context.is_empty() && self.reads_context() {
            inference_tensor::bail!("Penalty context is empty, this should not happen.");
        }

        self.apply_dry_penalty(&mut logits, context)?;
        self.apply_freq_pres_rep_penalty(&mut logits, context, prompt_len)?;
        self.apply_logits_bias(&mut logits);

        let vocab_size = logits.len();
        Tensor::from_vec(logits, vocab_size, &Device::Cpu)
    }

    fn apply_logits_bias(&self, logits: &mut [f32]) {
        for (&token_id, &bias) in &self.logits_bias {
            if let Some(logit) = logits.get_mut(token_id as usize) {
                *logit += bias;
            }
        }
    }

    // Frequency/presence penalties count sampled tokens only (OpenAI, vLLM); repetition penalty spans the prompt too (HF)
    fn apply_freq_pres_rep_penalty(
        &self,
        logits: &mut [f32],
        context: &[u32],
        prompt_len: usize,
    ) -> Result<()> {
        if self.frequency_penalty.is_some()
            || self.presence_penalty.is_some()
            || self.repetition_penalty.is_some()
        {
            let frequency_penalty = self.frequency_penalty.unwrap_or(0.);
            let presence_penalty = self.presence_penalty.unwrap_or(0.);
            let repetition_penalty = self.repetition_penalty.unwrap_or(1.);

            //mu[j] -> mu[j] - c[j] * alpha_frequency - float(c[j] > 0) * alpha_presence

            let mut generated_counts = vec![0.0f32; logits.len()];
            let mut seen = vec![false; logits.len()];
            for (idx, ctx) in context.iter().enumerate() {
                // Llama 3.2 uses a hack triggering this error... we wouldn't want a weight on it anyway
                if *ctx as usize >= logits.len() {
                    continue;
                }
                seen[*ctx as usize] = true;
                if idx >= prompt_len {
                    generated_counts[*ctx as usize] += 1.0;
                }
            }

            for (token_id, logit) in logits.iter_mut().enumerate() {
                let count = generated_counts[token_id];
                *logit = *logit
                    - count * frequency_penalty
                    - if count > 0.0 { 1. } else { 0. } * presence_penalty;

                if repetition_penalty != 1.0 && seen[token_id] {
                    if *logit > 0.0 {
                        *logit /= repetition_penalty;
                    } else {
                        *logit *= repetition_penalty;
                    }
                }
            }
        }
        Ok(())
    }

    /// Threshold for using parallel iteration in dry penalty.
    /// Below this, sequential is faster due to parallel overhead.
    const DRY_PENALTY_PAR_THRESHOLD: usize = 1024;

    fn apply_dry_penalty(&self, logits: &mut [f32], context: &[u32]) -> Result<()> {
        if let Some(ref params) = self.dry_params {
            if params.multiplier == 0. {
                return Ok(());
            }

            let last_token = *context.last().unwrap();

            // Use parallel iteration only for large contexts
            let match_indices: Vec<usize> = if context.len() > Self::DRY_PENALTY_PAR_THRESHOLD {
                context
                    .par_iter()
                    .enumerate()
                    .take(context.len() - 1)
                    .filter(|(_i, x)| last_token == **x)
                    .map(|(i, _)| i)
                    .collect()
            } else {
                context
                    .iter()
                    .enumerate()
                    .take(context.len() - 1)
                    .filter(|(_i, x)| last_token == **x)
                    .map(|(i, _)| i)
                    .collect()
            };

            let mut match_lengths = HashMap::new();

            for i in match_indices {
                let next_token = context[i + 1];

                if params.sequence_breakers.contains(&next_token) {
                    continue;
                }

                let mut match_length = 1;

                // Limit match length to avoid quadratic runtime and potential DoS with adversarial inputs.
                while match_length < 50 {
                    if match_length > i {
                        // Start of input
                        break;
                    }

                    let j = i - match_length;

                    let prev_tok = context[context.len() - (match_length + 1)];
                    if context[j] != prev_tok {
                        // Start of match reached
                        break;
                    }

                    if params.sequence_breakers.contains(&prev_tok) {
                        // Seq breaking tok reached
                        break;
                    }

                    match_length += 1;
                }

                #[allow(clippy::map_entry)]
                if match_lengths.contains_key(&next_token) {
                    match_lengths.insert(next_token, match_length.max(match_lengths[&next_token]));
                } else {
                    match_lengths.insert(next_token, match_length);
                }
            }

            // Actually apply penalties
            for (tok, match_len) in match_lengths {
                if match_len >= params.allowed_length {
                    // Llama 3.2 uses a hack triggering this error... we wouldn't want a weight on it anyway
                    if tok as usize >= logits.len() {
                        continue;
                    }
                    let penalty = params.multiplier
                        * params.base.powf((match_len - params.allowed_length) as f32);
                    logits[tok as usize] -= penalty;
                }
            }
        }
        Ok(())
    }

    /// Sample the provided tokens.
    ///
    /// If the temperature is `None`, argmax sampling is used. Otherwise, the selected sampling is used.
    /// With `top-p` sampling, if the `top-p` value is `<= 0.0` or `>= 1.0`, multinomial sampling is used.
    /// `context` is the full token history (prompt + generated); `prompt_len` marks where sampling started.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn sample(
        &self,
        logits: Tensor,
        context: &[u32],
        prompt_len: usize,
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
        sample_speculative: bool,
        multiple_sequences: bool,
    ) -> Result<Logprobs> {
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda()
            && self.can_sample_greedy_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
            )
        {
            let logits =
                self.apply_device_sparse_penalties_if_needed(logits, context, prompt_len)?;
            let logits = self.apply_device_logits_bias_if_needed(logits)?;
            return self.sample_greedy_on_device(logits);
        }

        #[cfg(feature = "cuda")]
        if logits.device().is_cuda()
            && self.can_sample_topk_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
                true,
            )
            && let Some(temperature) = self.temperature
        {
            let logits =
                self.apply_device_sparse_penalties_if_needed(logits, context, prompt_len)?;
            let logits = self.apply_device_logits_bias_if_needed(logits)?;
            return self.sample_topk_on_device(logits, temperature, rng);
        }

        // greedy on Vulkan reads back the argmax alone, as CUDA's top-1 does (no logprob or bytes: none was asked)
        if logits.device().is_vulkan()
            && self.can_sample_greedy_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
            )
            && !self.needs_penalties()
            && self.logits_bias.is_empty()
        {
            let token = logits
                .argmax(inference_tensor::D::Minus1)?
                .to_scalar::<u32>()?;
            return Ok(Logprobs {
                token,
                logprob: 0.0,
                top_logprobs: None,
            });
        }

        // a filtered sample on Vulkan reads back the row's ranked top-K, not the vocabulary
        if logits.device().is_vulkan()
            && !return_logprobs
            && !sample_speculative
            && self.can_rank_on_vulkan(&logits)
            && let Some(support) = self.vulkan_ranked_support(&logits, context, prompt_len)?
        {
            let distr = WeightedIndex::new(&support.sampling).map_err(|e| {
                Error::Msg(format!("Failed to construct the ranked top-k sampler: {e}"))
            })?;
            let selected = distr.sample(&mut *rng.lock().expect("could not lock rng mutex"));
            return Ok(Logprobs {
                token: support.tokens[selected],
                logprob: support.reporting[selected].ln(),
                top_logprobs: None,
            });
        }

        // likewise on CUDA, where a row is sampled alone (a grammar-constrained one, whose verify rows each sample
        // here); the batched device paths serve the rest
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda()
            && !return_logprobs
            && !sample_speculative
            && self.can_rank_on_cuda(&logits)
            && let Some(support) = self.cuda_ranked_support(&logits)?
        {
            let distr = WeightedIndex::new(&support.sampling).map_err(|e| {
                Error::Msg(format!("Failed to construct the ranked top-k sampler: {e}"))
            })?;
            let selected = distr.sample(&mut *rng.lock().expect("could not lock rng mutex"));
            return Ok(Logprobs {
                token: support.tokens[selected],
                logprob: support.reporting[selected].ln(),
                top_logprobs: None,
            });
        }

        #[cfg(feature = "metal")]
        if logits.device().is_metal()
            && self.can_sample_topk_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
                false,
            )
            && let Some(temperature) = self.temperature
        {
            let logits =
                self.apply_device_sparse_penalties_if_needed_metal(logits, context, prompt_len)?;
            return self.sample_topk_on_device_metal(logits, temperature, rng);
        }

        let logits = logits.to_vec1()?;
        let mut logits = self.apply_penalties(logits, context, prompt_len)?;
        for processor in &self.logits_processors {
            logits = processor.apply(&logits, context)?;
        }
        let next_token = if sample_speculative {
            match self.temperature {
                None => self.sample_speculative_top_kp_min_p(
                    inference_tensor::nn::ops::softmax_last_dim(&logits)?,
                    return_logprobs,
                    self.top_k,
                    self.top_p as f32,
                    self.min_p as f32,
                )?,
                Some(temperature) => {
                    let logits = (&logits / temperature)?;
                    let probs = inference_tensor::nn::ops::softmax_last_dim(&logits)?;

                    self.sample_speculative_top_kp_min_p(
                        probs,
                        return_logprobs,
                        self.top_k,
                        self.top_p as f32,
                        self.min_p as f32,
                    )?
                }
            }
        } else {
            match self.temperature {
                None => self.sample_argmax(logits, return_logprobs)?,
                Some(temperature) => {
                    let logits = (&logits / temperature)?;
                    let probs = inference_tensor::nn::ops::softmax_last_dim(&logits)?;
                    let probs: Vec<f32> = probs.to_vec1()?;

                    self.sample_top_kp_min_p(
                        &probs,
                        self.top_k,
                        self.top_p as f32,
                        self.min_p as f32,
                        return_logprobs,
                        rng,
                    )?
                }
            }
        };
        Ok(next_token)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CustomLogitsProcessor, ModelGenerationDefaults, NoRepeatNgram, SamplingParams, argmax_f32,
        kp_candidates, partial_sort_top_k, top_p_cutoff,
    };
    use inference_tensor::{Device, Tensor};
    use std::collections::HashMap;

    // the nucleus a top-p cut keeps, as `probs` with everything else zeroed
    fn nucleus(mut probs: Vec<f32>, idx_probs: &[(u32, f32)], cutoff: f32) -> Vec<f32> {
        let mut cumsum = 0.0f32;
        for (index, prob) in idx_probs {
            if cumsum >= cutoff {
                probs[*index as usize] = 0.0;
            } else {
                cumsum += prob;
            }
        }
        probs
    }

    // Ranking only a growing prefix keeps the same nucleus as sorting the whole vocabulary on a peaked distribution (the
    // first candidates suffice). Where the cut falls among many near-equal tokens (a long tail, or flat: the prefix grows
    // to every token) the f32 cutoff, summed in another order, can move it by a token, so there the kept set is pinned
    // as the most likely tokens and its mass to the full sort's
    #[test]
    fn a_ranked_prefix_keeps_the_full_sorts_nucleus() {
        const VOCAB: usize = 131_072;
        const TOP_P: f32 = 0.95;
        const MASS_TOLERANCE: f32 = 1e-4;
        // a name, whether the nucleus must match exactly, each token's weight
        type Shape = (&'static str, bool, fn(usize) -> f32);
        let shapes: [Shape; 3] = [
            ("peaked", true, |i| (-(i as f32) * 0.5).exp()),
            ("long tail", false, |i| {
                1.0 / (1.0 + (i * 7 % VOCAB) as f32).powf(1.1)
            }),
            ("flat", false, |i| {
                1.0 + ((i * 2_654_435_761) % 1_000) as f32 * 1e-6
            }),
        ];
        for (name, exact, shape) in shapes {
            let raw: Vec<f32> = (0..VOCAB).map(shape).collect();
            let total: f32 = raw.iter().sum();
            let probs: Vec<f32> = raw.iter().map(|p| p / total).collect();

            let mut full = probs.clone();
            let sorted = partial_sort_top_k(&mut full, VOCAB, true);
            let expected = nucleus(
                full,
                &sorted,
                top_p_cutoff(TOP_P, sorted.iter().map(|(_, p)| *p)),
            );

            let mut fast = probs.clone();
            let (prefix, cutoff) = kp_candidates(&mut fast, 0, TOP_P);
            let actual = nucleus(fast, &prefix, cutoff);

            if exact {
                assert_eq!(actual, expected, "{name}: nucleus");
            } else {
                // every kept token is at least as likely as every dropped one
                let least_kept = actual
                    .iter()
                    .copied()
                    .filter(|p| *p > 0.0)
                    .fold(f32::INFINITY, f32::min);
                let most_dropped = (0..VOCAB)
                    .filter(|&i| actual[i] == 0.0)
                    .map(|i| probs[i])
                    .fold(0.0f32, f32::max);
                assert!(
                    least_kept >= most_dropped,
                    "{name}: {least_kept} kept, {most_dropped} dropped"
                );
                let mass = |v: &[f32]| v.iter().sum::<f32>();
                assert!(
                    (mass(&actual) - mass(&expected)).abs() < MASS_TOLERANCE,
                    "{name}: kept mass {} against {}",
                    mass(&actual),
                    mass(&expected)
                );
            }
        }
    }

    // The device penalties match the host's on every verify row, as the counts grow and when the history is rewritten.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_penalties_match_the_host_per_verify_row() -> inference_tensor::Result<()> {
        use super::{CudaPenaltyCounts, Sampler};
        use inference_tensor::{Device, Tensor};
        crate::skip_without_cuda!();
        const VOCAB: usize = 64;
        const PROMPT_LEN: usize = 5;
        let dev = Device::new_cuda(0)?;
        let sampler = Sampler::new(
            Some(0.7),
            0,
            None,
            Some(0.3),
            Some(0.5),
            Some(1.25),
            None,
            20,
            0.95,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let penalties = sampler.cuda_penalties().expect("penalized sampler");
        let mut counts = None;
        // a token past the vocab is ignored on both paths
        let mut tokens: Vec<u32> = vec![3, 9, 3, 70, 12, 9, 40, 9];
        let drafts = vec![12u32, 51, 3];
        for step in 0..3 {
            if step == 1 {
                tokens.extend([51, 2]);
            }
            if step == 2 {
                tokens.truncate(6);
                tokens.push(33);
            }
            let rows = drafts.len() + 1;
            let host: Vec<f32> = (0..rows * VOCAB)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
                .collect();
            let logits = Tensor::from_slice(&host, (rows, VOCAB), &dev)?;
            let draft_tensor = Tensor::from_slice(&drafts, drafts.len(), &dev)?;
            let device = CudaPenaltyCounts::penalize(
                &mut counts,
                &logits,
                &tokens,
                PROMPT_LEN,
                Some(&draft_tensor),
                penalties,
            )?
            .to_vec2::<f32>()?;
            for (row, device_row) in device.iter().enumerate() {
                let mut context = tokens.clone();
                context.extend(&drafts[..row]);
                let mut expected = host[row * VOCAB..(row + 1) * VOCAB].to_vec();
                sampler.apply_freq_pres_rep_penalty(&mut expected, &context, PROMPT_LEN)?;
                for (v, (a, b)) in device_row.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "step {step} row {row} token {v}: {a} vs {b}"
                    );
                }
            }
        }
        Ok(())
    }

    // Metal's penalties are the host's and its draw is of the exact ranked nucleus, for a row inside a batch of logits
    #[cfg(feature = "metal")]
    #[test]
    fn metal_samples_a_penalized_row_of_a_batch() -> inference_tensor::Result<()> {
        use super::Sampler;
        use rand::{
            SeedableRng,
            distr::{Distribution, weighted::WeightedIndex},
        };
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};
        const ROWS: usize = 3;
        const PROMPT_LEN: usize = 4;
        const SEEDS: u64 = 12;
        const TEMPERATURE: f64 = 0.7;
        const TOP_K: usize = 20;
        const TOP_P: f64 = 0.95;
        let metal = Device::new_metal(0)?;
        // a token past the vocab is ignored, and one repeats
        let context = [3u32, 9, 3, 100_000, 12, 9, 40, 9];
        // fewer tokens than a block of the top-k kernel, and several blocks with a partial one
        for vocab in [64usize, 5003] {
            let host = (0..ROWS * vocab)
                .map(|i| ((i * 7919 % 10_007) as f32 - 5000.0) / 700.0)
                .collect::<Vec<_>>();
            let logits = Tensor::from_slice(&host, (ROWS, vocab), &metal)?;
            for (frequency, presence, repetition) in [
                (None, None, None),
                (Some(0.7), Some(0.5), None),
                (Some(0.3), None, Some(1.25)),
            ] {
                let sampler = Sampler::new(
                    Some(TEMPERATURE),
                    0,
                    None,
                    frequency,
                    presence,
                    repetition,
                    None,
                    TOP_K as i64,
                    TOP_P,
                    0.0,
                    HashMap::new(),
                    vec![],
                )
                .unwrap();
                for row in 0..ROWS {
                    let penalized = sampler
                        .apply_device_sparse_penalties_if_needed_metal(
                            logits.get(row)?,
                            &context,
                            PROMPT_LEN,
                        )?
                        .to_vec1::<f32>()?;
                    let mut expected = host[row * vocab..][..vocab].to_vec();
                    sampler.apply_freq_pres_rep_penalty(&mut expected, &context, PROMPT_LEN)?;
                    for (token, (a, b)) in penalized.iter().zip(&expected).enumerate() {
                        assert!((a - b).abs() < 1e-5, "row {row} token {token}: {a} vs {b}");
                    }
                    let total = expected.iter().map(|v| (f64::from(*v) / TEMPERATURE).exp());
                    let total = total.sum::<f64>();
                    let mut ranked = (0..vocab as u32).collect::<Vec<_>>();
                    ranked.sort_by(|a, b| expected[*b as usize].total_cmp(&expected[*a as usize]));
                    let chance = |token: &u32| {
                        (f64::from(expected[*token as usize]) / TEMPERATURE).exp() / total
                    };
                    let cutoff = TOP_P * ranked[..TOP_K].iter().map(chance).sum::<f64>();
                    let mut mass = 0.0;
                    let probs = ranked[..TOP_K].iter().map(|token| {
                        let kept = mass < cutoff;
                        mass += chance(token);
                        if kept { chance(token) as f32 } else { 0.0 }
                    });
                    let probs = probs.collect::<Vec<_>>();
                    let nucleus = WeightedIndex::new(&probs).unwrap();
                    for seed in 0..SEEDS {
                        let want = nucleus.sample(&mut Isaac64Rng::seed_from_u64(seed));
                        let got = sampler.sample(
                            logits.get(row)?,
                            &context,
                            PROMPT_LEN,
                            false,
                            Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed))),
                            false,
                            false,
                        )?;
                        assert_eq!(got.token, ranked[want], "row {row} seed {seed}");
                        let (got, want) = (got.logprob, probs[want].ln());
                        assert!(
                            (got - want).abs() < 1e-4,
                            "{vocab} row {row} seed {seed}: {got} for {want}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // A draw over the nucleus's tokens alone picks the token a draw over the whole vocabulary would, seed for seed
    #[test]
    fn a_draw_over_the_candidates_picks_the_full_vocabularys_token() {
        use super::Sampler;
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};
        const VOCAB: usize = 131_072;
        const TOP_P: f32 = 0.95;
        const DRAWS: u64 = 200;
        let sampler = Sampler::new(
            None,
            10,
            None,
            None,
            None,
            None,
            None,
            32,
            0.1,
            0.05,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        // ranks scattered over the vocabulary, so most likely first is not token order
        const SCATTER: usize = 7919;
        let mut raw = vec![0.0f32; VOCAB];
        for rank in 0..VOCAB {
            raw[rank * SCATTER % VOCAB] = (-(rank as f32) * 0.05).exp();
        }
        let total: f32 = raw.iter().sum();
        let probs: Vec<f32> = raw.iter().map(|p| p / total).collect();

        let mut full = probs.clone();
        let sorted = partial_sort_top_k(&mut full, VOCAB, true);
        let nucleus_probs = nucleus(
            full,
            &sorted,
            top_p_cutoff(TOP_P, sorted.iter().map(|(_, p)| *p)),
        );
        for seed in 0..DRAWS {
            let rng = || Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed)));
            let candidates = sampler
                .sample_top_kp_min_p(&probs, 0, TOP_P, 0.0, false, rng())
                .unwrap();
            let whole = sampler
                .sample_multinomial(&nucleus_probs, &probs, false, rng())
                .unwrap();
            assert_eq!(candidates.token, whole.token, "seed {seed}");
            assert_eq!(candidates.logprob, whole.logprob, "seed {seed}");
        }
    }

    #[test]
    fn test_argmax() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::Arc;
        use std::sync::Mutex;

        let sampler = Sampler::new(
            None,
            10,
            None,
            None,
            None,
            None,
            None,
            32,
            0.1,
            0.05,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let logits = Tensor::from_vec(vec![-3.0f32, -1.0, -2.0], 3, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));
        let res = sampler
            .sample(logits, &[0, 1, 2], 0, true, rng, false, false)
            .unwrap();
        assert_eq!(res.token, 1);
        let expected = -1.0f32 - ((-3.0f32).exp() + (-1.0f32).exp() + (-2.0f32).exp()).ln();
        assert!((res.logprob - expected).abs() < 1e-6);
        let selected = res
            .top_logprobs
            .unwrap()
            .into_iter()
            .find(|top| top.token == 1)
            .unwrap();
        assert!((selected.logprob - expected).abs() < 1e-6);
        // without top logprobs the chosen token's logprob comes from one pass, not the softmax
        let logits = Tensor::from_vec(vec![-3.0f32, -1.0, -2.0], 3, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));
        let res = sampler
            .sample(logits, &[0, 1, 2], 0, false, rng, false, false)
            .unwrap();
        assert_eq!(res.token, 1);
        assert!(res.top_logprobs.is_none());
        assert!((res.logprob - expected).abs() < 1e-6);
    }

    #[test]
    fn argmax_uses_first_maximum_and_rejects_invalid_rows() {
        assert_eq!(argmax_f32(&[-2.0, 4.0, 4.0, 1.0]).unwrap(), 1);
        assert_eq!(argmax_f32(&[f32::NEG_INFINITY, -3.0, 2.0]).unwrap(), 2);
        assert!(argmax_f32(&[0.0, f32::NAN]).is_err());
        assert!(argmax_f32(&[0.0, f32::INFINITY]).is_err());
        assert!(argmax_f32(&[f32::NEG_INFINITY, f32::NEG_INFINITY]).is_err());
        assert!(argmax_f32(&[]).is_err());
    }

    #[test]
    fn top_k_ties_prefer_lower_token_ids_at_the_boundary() {
        let mut probs = vec![0.1, 0.5, 0.5, 0.5, 0.2];
        let selected = partial_sort_top_k(&mut probs, 2, true);

        assert_eq!(selected, vec![(1, 0.5), (2, 0.5)]);
        assert_eq!(probs, vec![0.0, 0.5, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn test_gumbel_speculative() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::Arc;
        use std::sync::Mutex;

        let sampler = Sampler::new(
            None,
            10,
            None,
            None,
            None,
            None,
            None,
            32,
            0.1,
            0.05,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let logits = Tensor::from_vec(vec![0.0f32, 1.0, 2.0], 3, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));
        let res = sampler
            .sample(logits, &[0, 1, 2], 0, false, rng, true, false)
            .unwrap();
        assert_eq!(res.token, 2);
        assert_eq!(res.top_logprobs, None);
        let expected = 2.0f32 - (0.0f32.exp() + 1.0f32.exp() + 2.0f32.exp()).ln();
        assert!((res.logprob - expected).abs() < 1e-6);
    }

    // the close marker's push starts at the budget and grows a step per token, inside an open block only
    #[test]
    fn a_reasoning_budget_pushes_the_close_marker_past_the_budget() {
        const OPEN: u32 = 7;
        const CLOSE: u32 = 8;
        let budget = super::ReasoningBudget {
            start: 2,
            open: Some(OPEN),
            close: vec![CLOSE],
            budget: 3,
        };
        let bias = |context: &[u32]| budget.bias(context).map(|(_, bias)| bias);
        let thought = |n: usize| {
            [1, OPEN]
                .into_iter()
                .chain(std::iter::repeat_n(2, n))
                .collect::<Vec<_>>()
        };
        assert_eq!(bias(&thought(2)), None);
        let at_budget = bias(&thought(3)).unwrap();
        let past = bias(&thought(4)).unwrap();
        assert!(at_budget > 0.0 && past > at_budget);
        assert!(bias(&thought(10_000)).unwrap() <= super::REASONING_BUDGET_MAX_BIAS);
        // a closed block is left alone, and another one opened after it counts from its own start
        let mut closed = thought(10);
        closed.push(CLOSE);
        assert_eq!(bias(&closed), None);
        closed.extend([OPEN, 2, 2]);
        assert_eq!(bias(&closed), None);
        closed.push(2);
        assert_eq!(bias(&closed), Some(at_budget));
        let logits = Tensor::new(&[0f32; 10], &Device::Cpu).unwrap();
        let pushed = budget
            .apply(&logits, &thought(4))
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(pushed[CLOSE as usize], past);
        assert!(
            pushed
                .iter()
                .enumerate()
                .all(|(i, v)| i == CLOSE as usize || *v == 0.0)
        );
    }

    #[test]
    fn a_reasoning_budget_writes_a_close_marker_of_several_tokens_to_its_end() {
        const CLOSE: [u32; 3] = [8, 9, 8];
        let budget = super::ReasoningBudget {
            start: 1,
            open: None,
            close: CLOSE.to_vec(),
            budget: 2,
        };
        // within the budget even a marker the model began is its own affair
        assert_eq!(budget.bias(&[1, 8]), None);
        let (token, bias) = budget.bias(&[1, 2, 2]).unwrap();
        assert!(token == CLOSE[0] && bias < super::REASONING_BUDGET_MAX_BIAS);
        let forced = |token| Some((token, super::REASONING_BUDGET_MAX_BIAS));
        assert_eq!(budget.bias(&[1, 2, 2, 8]), forced(CLOSE[1]));
        assert_eq!(budget.bias(&[1, 2, 2, 8, 9]), forced(CLOSE[2]));
        assert_eq!(budget.bias(&[1, 2, 2, 8, 9, 8]), None);
        assert_eq!(budget.bias(&[1, 2, 2, 8, 9, 8, 2, 2]), None);
    }

    #[test]
    fn test_speculative_candidate_probs_use_sampling_filters() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};

        let sampler = Sampler::new(
            Some(1.0),
            10,
            None,
            None,
            None,
            None,
            None,
            1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let logits = Tensor::from_vec(vec![0.0f32, 1.0, 2.0], 3, &Device::Cpu).unwrap();
        let context = [0u32];
        let target_probs = sampler
            .speculative_target_probs(logits.clone(), &context, 0)
            .unwrap();
        let candidate_probs = sampler
            .speculative_candidate_probs(logits, &context, 0)
            .unwrap();

        assert_eq!(candidate_probs, target_probs.sampling);
        assert_eq!(candidate_probs, vec![0.0, 0.0, 1.0]);
        let expected = [
            1.0f32 / (1.0 + 1.0f32.exp() + 2.0f32.exp()),
            1.0f32.exp() / (1.0 + 1.0f32.exp() + 2.0f32.exp()),
            2.0f32.exp() / (1.0 + 1.0f32.exp() + 2.0f32.exp()),
        ];
        for (actual, expected) in target_probs.reporting.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn test_min_p_applies_without_top_p() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};

        let sampler = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            3,
            1.0,
            0.4,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let logits =
            Tensor::from_vec(vec![0.0f32, 2.0f32.ln(), 4.0f32.ln()], 3, &Device::Cpu).unwrap();
        let probs = sampler
            .speculative_candidate_probs(logits, &[0], 0)
            .unwrap();

        assert!((probs[0] - 0.0).abs() < 1e-6);
        assert!((probs[1] - 1.0 / 3.0).abs() < 1e-6);
        assert!((probs[2] - 2.0 / 3.0).abs() < 1e-6);
    }

    // a tie goes to the lower index, and the logprob is the tempered distribution's
    #[test]
    fn top_1_sampling_at_a_temperature_takes_the_argmax() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};

        let sampler = Sampler::new(
            Some(0.7),
            0,
            None,
            None,
            None,
            None,
            None,
            1,
            0.9,
            0.05,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let values = vec![1.0f32, 3.0, 3.0, 0.5];
        let logits = || Tensor::from_vec(values.clone(), 4, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(7)));
        let tempered: Vec<f32> = values.iter().map(|v| (v / 0.7).exp()).collect();
        let want = (tempered[1] / tempered.iter().sum::<f32>()).ln();
        for _ in 0..8 {
            let result = sampler
                .sample(logits(), &[0], 0, false, rng.clone(), false, false)
                .unwrap();
            assert_eq!(result.token, 1);
            assert!((result.logprob - want).abs() < 1e-5);
        }
        let probs = sampler
            .speculative_candidate_probs(logits(), &[0], 0)
            .unwrap();
        assert_eq!(probs, [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_top_logprobs_use_unfiltered_distribution() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};

        let sampler = Sampler::new(
            Some(1.0),
            3,
            None,
            None,
            None,
            None,
            None,
            1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let logits =
            Tensor::from_vec(vec![0.0f32, 2.0f32.ln(), 3.0f32.ln()], 3, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));

        let result = sampler
            .sample(logits, &[0], 0, true, rng, false, false)
            .unwrap();

        assert_eq!(result.token, 2);
        let top = result.top_logprobs.unwrap();
        assert_eq!(top.len(), 3);
        let expected = [1.0f32 / 6.0, 2.0 / 6.0, 3.0 / 6.0];
        for item in top {
            assert!((item.logprob - expected[item.token as usize].ln()).abs() < 1e-6);
        }
    }

    #[test]
    fn test_logits_bias_suppresses_argmax_token() {
        use super::Sampler;
        use inference_tensor::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::Arc;
        use std::sync::Mutex;

        let sampler = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            HashMap::from([(2, -1.0e9)]),
            vec![],
        )
        .unwrap();
        let logits = Tensor::from_vec(vec![0.0f32, 1.0, 10.0], 3, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));
        let res = sampler
            .sample(logits, &[0], 0, false, rng, false, false)
            .unwrap();

        assert_eq!(res.token, 1);
    }

    // a device token batch adds the bias row before its argmax, so a biased greedy row picks what the host sampler would
    #[test]
    fn a_biased_greedy_sampler_has_a_device_plan_whose_bias_row_moves_the_argmax() {
        use super::Sampler;

        let sampler = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            HashMap::from([(2, -1.0e9), (7, 3.0)]),
            vec![],
        )
        .unwrap();
        assert!(sampler.device_sampling_plan(false).is_none());
        assert!(
            sampler
                .resident_sampling_plan(false)
                .unwrap()
                .kind
                .is_argmax()
        );
        let logits = Tensor::new(&[[0.0f32, 1.0, 10.0]], &Device::Cpu).unwrap();
        let bias = sampler
            .device_logits_bias(3, &Device::Cpu)
            .unwrap()
            .unwrap();
        assert_eq!(bias.to_vec2::<f32>().unwrap(), [[0.0, 0.0, -1.0e9]]);
        let token = logits
            .add(&bias)
            .unwrap()
            .argmax(1)
            .unwrap()
            .to_vec1::<u32>()
            .unwrap();
        assert_eq!(token, [1]);
    }

    // transformers' NoRepeatNGramLogitsProcessor: the last n-1 tokens recur, so what followed them is barred
    #[test]
    fn a_repeated_ngram_prefix_bans_the_tokens_that_followed_it() {
        let banned = |n, context: &[u32]| NoRepeatNgram(n).banned(context);
        assert_eq!(banned(3, &[1, 2, 3, 4, 1, 2]), [3]);
        assert_eq!(banned(3, &[1, 2, 3, 1, 2, 5, 1, 2]), [3, 5]);
        assert_eq!(banned(2, &[7, 7]), [7]);
        assert!(banned(3, &[1, 2]).is_empty());
        assert!(banned(4, &[1, 2, 3]).is_empty());
        let logits = Tensor::new(&[0.0f32, 1.0, 2.0, 3.0], &Device::Cpu).unwrap();
        let processed = NoRepeatNgram(2).apply(&logits, &[3, 1, 3]).unwrap();
        assert_eq!(
            processed.to_vec1::<f32>().unwrap(),
            [0.0, f32::NEG_INFINITY, 2.0, 3.0]
        );
    }

    #[test]
    fn test_apply_model_defaults() {
        let mut params = SamplingParams::neutral();
        params.apply_model_defaults(&ModelGenerationDefaults {
            do_sample: Some(true),
            temperature: Some(1.0),
            top_k: Some(32),
            top_p: Some(0.9),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            max_new_tokens: Some(256),
            max_length: None,
            suppress_tokens: Some(vec![258882, 258883]),
            no_repeat_ngram_size: Some(6),
        });

        assert_eq!(params.temperature, Some(1.0));
        assert_eq!(params.no_repeat_ngram_size, Some(6));
        assert_eq!(params.top_k, Some(32));
        assert_eq!(params.top_p, Some(0.9));
        assert_eq!(params.min_p, Some(0.05));
        assert_eq!(params.repetition_penalty, Some(1.1));
        assert_eq!(params.max_len, Some(256));
        assert_eq!(
            params.logits_bias.as_ref().unwrap().get(&258882),
            Some(&-1.0e9)
        );
        assert_eq!(
            params.logits_bias.as_ref().unwrap().get(&258883),
            Some(&-1.0e9)
        );
    }

    #[test]
    fn test_apply_model_defaults_disables_sampling_when_requested() {
        let mut params = SamplingParams {
            temperature: Some(0.7),
            top_k: Some(40),
            top_p: Some(0.9),
            min_p: Some(0.1),
            ..SamplingParams::neutral()
        };
        params.apply_model_defaults(&ModelGenerationDefaults {
            do_sample: Some(false),
            ..Default::default()
        });

        assert_eq!(params.temperature, None);
        assert_eq!(params.top_k, Some(1));
        assert_eq!(params.top_p, None);
        assert_eq!(params.min_p, None);
    }

    #[test]
    fn sampling_params_ignore_eos_is_backward_compatible() {
        let mut serialized = serde_json::to_value(SamplingParams::neutral()).unwrap();
        serialized.as_object_mut().unwrap().remove("ignore_eos");

        let params: SamplingParams = serde_json::from_value(serialized).unwrap();
        assert!(!params.ignore_eos);

        let mut params = SamplingParams::neutral();
        params.ignore_eos = true;
        let params: SamplingParams =
            serde_json::from_value(serde_json::to_value(params).unwrap()).unwrap();
        assert!(params.ignore_eos);
    }

    #[test]
    fn test_do_sample_false_overrides_sampling_defaults() {
        let mut params = SamplingParams::neutral();
        params.apply_model_defaults(&ModelGenerationDefaults {
            do_sample: Some(false),
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.9),
            min_p: Some(0.05),
            ..Default::default()
        });

        assert_eq!(params.temperature, None);
        assert_eq!(params.top_k, Some(1));
        assert_eq!(params.top_p, None);
        assert_eq!(params.min_p, None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batch_plan_covers_greedy_top_k_and_categorical() {
        use super::{DeviceSamplingKind, Sampler};

        let greedy = Sampler::new(
            None,
            0,
            None,
            Some(0.0),
            Some(0.0),
            Some(1.0),
            None,
            -1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let greedy_plan = greedy.device_sampling_plan(false).unwrap();
        assert!(matches!(greedy_plan.kind, DeviceSamplingKind::Greedy));
        assert_eq!(greedy_plan.inverse_temperature, 1.0);
        assert!(greedy.resident_sampling_plan(false).is_some());
        assert!(greedy.cuda_speculative_sampling_plan(false).is_none());

        let mut penalized = greedy.clone();
        penalized.repetition_penalty = Some(1.1);
        assert!(penalized.device_sampling_plan(false).is_none());
        let mut biased = greedy.clone();
        biased.logits_bias.insert(1, 1.0);
        assert!(biased.device_sampling_plan(false).is_none());
        let mut processed = greedy.clone();
        processed.logits_processors.push(std::sync::Arc::new(
            |logits: &inference_tensor::Tensor, _context: &[u32]| Ok(logits.clone()),
        ));
        assert!(processed.device_sampling_plan(false).is_none());

        let top_k = Sampler::new(
            Some(0.5),
            0,
            None,
            None,
            None,
            None,
            None,
            64,
            0.9,
            0.05,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let top_k_plan = top_k.device_sampling_plan(false).unwrap();
        assert!(matches!(
            top_k_plan.kind,
            DeviceSamplingKind::TopK { k: 64 }
        ));
        assert_eq!(top_k_plan.inverse_temperature, 2.0);
        assert!(top_k.resident_sampling_plan(false).is_some());
        assert!(top_k.device_sampling_plan(true).is_none());
        let speculative_top_k = top_k.cuda_speculative_sampling_plan(false).unwrap();
        assert_eq!(speculative_top_k.inverse_temperature, 2.0);
        assert_eq!(speculative_top_k.top_k, 64);
        assert_eq!(speculative_top_k.top_p, 0.9);
        assert_eq!(speculative_top_k.min_p, 0.05);

        let top_one = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            1,
            0.9,
            0.05,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let top_one_plan = top_one.device_sampling_plan(false).unwrap();
        assert!(top_one_plan.kind.is_argmax());

        let unbounded = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let unbounded_plan = unbounded.device_sampling_plan(false).unwrap();
        assert!(matches!(
            unbounded_plan.kind,
            DeviceSamplingKind::Categorical
        ));
        assert!(unbounded.resident_sampling_plan(false).is_none());
        let speculative_unbounded = unbounded.cuda_speculative_sampling_plan(false).unwrap();
        assert_eq!(speculative_unbounded.top_k, 0);
        assert_eq!(speculative_unbounded.top_p, 1.0);
        assert_eq!(speculative_unbounded.min_p, 0.0);

        let mut filtered = unbounded;
        filtered.top_p = 0.9;
        assert!(matches!(
            filtered.device_sampling_plan(false).unwrap().kind,
            DeviceSamplingKind::Nucleus
        ));
        assert!(filtered.resident_sampling_plan(false).is_some());
        let speculative_filtered = filtered.cuda_speculative_sampling_plan(false).unwrap();
        assert_eq!(speculative_filtered.top_k, 0);
        assert_eq!(speculative_filtered.top_p, 0.9);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_packed_row_uses_full_distribution_logprob() {
        use super::Sampler;
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;

        let sampler = Sampler::new(
            Some(2.0),
            0,
            None,
            None,
            None,
            None,
            None,
            1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let plan = sampler.device_sampling_plan(false).unwrap();
        let packed = [4.0, 2.0, 1.0, 7.0, 8.0, 9.0, 2.0, 2.0];
        let mut rng = Isaac64Rng::seed_from_u64(42);

        let sampled = sampler
            .sample_cuda_topk_packed_row(&packed, 3, plan, &mut rng)
            .unwrap();

        assert_eq!(sampled.token, 7);
        assert!((sampled.logprob - 0.5f32.ln()).abs() < 1e-6);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_ranked_topk_matches_packed_reference_for_fixed_seeds() {
        use super::Sampler;
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;

        for k in [20, 32] {
            let sampler = Sampler::new(
                Some(0.8),
                0,
                None,
                None,
                None,
                None,
                None,
                k as i64,
                0.37,
                0.05,
                HashMap::new(),
                vec![],
            )
            .unwrap();
            let plan = sampler.device_sampling_plan(false).unwrap();
            let values = (0..k)
                .map(|slot| 5.0 - (slot / 4) as f32 * 0.25)
                .collect::<Vec<_>>();
            let indices = (0..k).map(|slot| (1000 + slot) as f32).collect::<Vec<_>>();
            let scaled_max = values[0] * plan.inverse_temperature;
            let probabilities = values
                .iter()
                .map(|value| (*value * plan.inverse_temperature - scaled_max).exp())
                .collect::<Vec<_>>();
            let denominator = probabilities.iter().sum::<f32>();
            let cutoff = 0.37 * denominator;
            let mut cumulative = 0.0f32;
            let mut support = 0;
            for probability in &probabilities {
                if cumulative >= cutoff {
                    break;
                }
                cumulative += probability;
                support += 1;
            }

            let mut ranked = Vec::with_capacity(2 * k);
            ranked.extend_from_slice(&values);
            ranked.extend_from_slice(&indices);
            let mut full = ranked.clone();
            full.extend_from_slice(&[denominator, scaled_max]);

            for seed in 0..256 {
                let mut reference_rng = Isaac64Rng::seed_from_u64(seed);
                let reference = sampler
                    .sample_cuda_topk_packed_row(&full, k, plan, &mut reference_rng)
                    .unwrap();
                let mut ranked_rng = Isaac64Rng::seed_from_u64(seed);
                let actual = sampler
                    .sample_cuda_ranked_topk_packed_row(&ranked, k, plan, &mut ranked_rng)
                    .unwrap();

                assert_eq!(actual.token, reference.token);
                assert_eq!(actual.logprob, reference.logprob);
                assert!((actual.token as usize) < 1000 + support);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn resident_unit_uniform_matches_weighted_index_for_fixed_seeds() {
        use super::weighted_index_from_unit_f32;
        use rand::{
            RngCore, SeedableRng,
            distr::{Distribution, Uniform, weighted::WeightedIndex},
        };
        use rand_isaac::Isaac64Rng;

        let top_p_truncated = |mut weights: Vec<f32>, top_p: f32| {
            let cutoff = top_p * weights.iter().sum::<f32>();
            let mut cumulative = 0.0f32;
            for weight in &mut weights {
                if cumulative >= cutoff {
                    *weight = 0.0;
                } else {
                    cumulative += *weight;
                }
            }
            weights
        };
        let distributions = [
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0.0, 0.125, 0.0, 8.0, 1.0],
            vec![1.0e-7, 3.0e-5, 0.25, 9.0],
            top_p_truncated(vec![0.42, 0.31, 0.17, 0.07, 0.03], 0.72),
            top_p_truncated(vec![1.0; 20], 0.95),
        ];
        let unit = Uniform::new(0.0f32, 1.0f32).unwrap();

        for weights in distributions {
            let reference = WeightedIndex::new(&weights).unwrap();
            for seed in 0..4096 {
                let mut reference_rng = Isaac64Rng::seed_from_u64(seed);
                let expected = reference.sample(&mut reference_rng);
                let expected_next = reference_rng.next_u64();

                let mut resident_rng = Isaac64Rng::seed_from_u64(seed);
                let uniform = unit.sample(&mut resident_rng);
                let actual = weighted_index_from_unit_f32(&weights, uniform).unwrap();
                let actual_next = resident_rng.next_u64();

                assert_eq!(actual, expected, "seed={seed}, weights={weights:?}");
                assert_eq!(actual_next, expected_next, "seed={seed}");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_categorical_row_parses_token_and_logprob() {
        use super::Sampler;

        let sampler = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let sampled = sampler.sample_cuda_categorical_row(&[17.0, -2.5]).unwrap();

        assert_eq!(sampled.token, 17);
        assert_eq!(sampled.logprob, -2.5);
        assert!(
            sampler
                .sample_cuda_categorical_row(&[f32::NAN, f32::NAN])
                .is_err()
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_top1_parser_rejects_invalid_output() {
        use super::Sampler;

        assert_eq!(Sampler::cuda_top1_token([3.0, 9.0]).unwrap(), 9);
        assert!(Sampler::cuda_top1_token([f32::NAN, f32::NAN]).is_err());
        assert!(Sampler::cuda_top1_token([3.0, -1.0]).is_err());
        assert!(Sampler::cuda_top1_token([3.0, 1.5]).is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_top1_row_uses_zero_logprob_and_validates_shape() {
        use super::Sampler;

        let sampler = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let sampled = sampler.sample_cuda_top1_row(&[4.5, 17.0]).unwrap();

        assert_eq!(sampled.token, 17);
        assert_eq!(sampled.logprob, 0.0);
        assert!(sampler.sample_cuda_top1_row(&[4.5]).is_err());
        assert!(sampler.sample_cuda_top1_row(&[f32::NAN, f32::NAN]).is_err());
    }

    // a CUDA row ranked on the device keeps the support a row ranked on the host does, and refuses a nucleus past K
    #[cfg(feature = "cuda")]
    #[test]
    fn a_cuda_ranked_row_keeps_the_hosts_support() -> inference_tensor::Result<()> {
        use super::{Sampler, ranked_support};
        crate::skip_without_cuda!();
        const VOCAB: usize = 131_072;
        const PROB_TOLERANCE: f32 = 1e-5;
        let device = Device::new_cuda(0).unwrap();
        let temperature = 0.8f64;
        let inv = (1.0 / temperature) as f32;
        let peaked: Vec<f32> = (0..VOCAB)
            .map(|i| -0.12 * ((i * 7919) % VOCAB) as f32 + if i % 9 == 0 { 0.5 } else { 0.0 })
            .collect();
        let flat: Vec<f32> = (0..VOCAB).map(|i| ((i * 31) % 17) as f32 * 0.01).collect();
        for (row, top_p, fits) in [(&peaked, 0.95f64, true), (&flat, 0.95, false)] {
            let sampler = Sampler::new(
                Some(temperature),
                0,
                None,
                None,
                None,
                None,
                None,
                0,
                top_p,
                0.0,
                HashMap::new(),
                vec![],
            )
            .unwrap();
            let logits = Tensor::from_vec(row.clone(), VOCAB, &device).unwrap();
            assert!(sampler.can_rank_on_cuda(&logits));
            let device_support = sampler.cuda_ranked_support(&logits).unwrap();
            assert_eq!(device_support.is_some(), fits, "top-p {top_p}");
            let Some(device_support) = device_support else {
                continue;
            };
            let k = crate::ops::cuda_topk_ranked_packed_max_k(VOCAB).unwrap();
            let mut order: Vec<usize> = (0..VOCAB).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let scaled_max = row[order[0]] * inv;
            let denom: f32 = row.iter().map(|v| (v * inv - scaled_max).exp()).sum();
            let mut packed: Vec<f32> = order[..k].iter().map(|&i| row[i]).collect();
            packed.extend(order[..k].iter().map(|&i| i as f32));
            packed.extend([denom, scaled_max]);
            let host_support = ranked_support(&packed, inv, 0, top_p as f32, 0.0).unwrap();
            assert_eq!(device_support.tokens, host_support.tokens);
            for (device_prob, host_prob) in
                device_support.sampling.iter().zip(&host_support.sampling)
            {
                assert!(
                    (device_prob - host_prob).abs() < PROB_TOLERANCE,
                    "{device_prob} against {host_prob}"
                );
            }
        }
        Ok(())
    }

    // the ranked top-K a row filters as the CPU does: top-k, top-p, min-p and their mixes, a nucleus past K refused
    #[test]
    fn a_ranked_row_filters_as_the_cpu_does() {
        use super::{Sampler, ranked_support};
        const VOCAB: usize = 4096;
        const K: usize = 128;
        let temperature = 0.8f64;
        let inv = (1.0 / temperature) as f32;
        // a peaked row whose nucleus fits in K, and a flat one whose 0.95 nucleus does not
        let peaked: Vec<f32> = (0..VOCAB)
            .map(|i| -0.12 * ((i * 7919) % VOCAB) as f32 + if i % 9 == 0 { 0.5 } else { 0.0 })
            .collect();
        let flat: Vec<f32> = (0..VOCAB).map(|i| ((i * 31) % 17) as f32 * 0.01).collect();
        for (row, filters, fits) in [
            (&peaked, (0i64, 0.95f64, 0.0f64), true),
            (&peaked, (40, 0.9, 0.0), true),
            (&peaked, (0, 0.0, 0.05), true),
            (&peaked, (64, 0.8, 0.1), true),
            (&flat, (0, 0.95, 0.0), false),
            (&flat, (50, 0.95, 0.0), true),
        ] {
            let (top_k, top_p, min_p) = filters;
            let sampler = Sampler::new(
                Some(temperature),
                0,
                None,
                None,
                None,
                None,
                None,
                top_k,
                top_p,
                min_p,
                HashMap::new(),
                vec![],
            )
            .unwrap();
            let mut order: Vec<usize> = (0..VOCAB).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let scaled_max = row[order[0]] * inv;
            let denom: f32 = row.iter().map(|v| (v * inv - scaled_max).exp()).sum();
            let mut packed: Vec<f32> = order[..K].iter().map(|&i| row[i]).collect();
            packed.extend(order[..K].iter().map(|&i| i as f32));
            packed.extend([denom, scaled_max]);
            let support = ranked_support(&packed, inv, top_k, top_p as f32, min_p as f32);
            assert_eq!(support.is_some(), fits, "{filters:?}");
            let Some(support) = support else { continue };
            let want = sampler
                .speculative_target_probs(
                    Tensor::new(row.as_slice(), &Device::Cpu).unwrap(),
                    &[0],
                    1,
                )
                .unwrap()
                .sampling;
            let total: f32 = support.sampling.iter().sum();
            let mut got = vec![0.0f32; VOCAB];
            for (token, prob) in support.tokens.iter().zip(&support.sampling) {
                got[*token as usize] = prob / total;
            }
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() < 1e-5, "{filters:?} token {i}: {g} vs {w}");
            }
        }
    }

    // the device's draw over a ranked row keeps the host's filtered support, and lands each uniform on the token the
    // host's cumulative mass does
    #[test]
    fn a_vulkan_ranked_draw_matches_the_hosts_support() {
        use super::Sampler;
        let Ok(vk) = Device::new_vulkan(0) else {
            return;
        };
        const VOCAB: usize = 4096;
        let row: Vec<f32> = (0..VOCAB)
            .map(|i| -0.05 * ((i * 7919) % VOCAB) as f32 + 6.0)
            .collect();
        // (temperature, top-k, top-p, min-p)
        for (temperature, top_k, top_p, min_p) in [
            (0.7, 0, 0.95, 0.0),
            (1.0, 40, 1.0, 0.0),
            (0.6, 20, 0.9, 0.0),
            (1.2, 0, 1.0, 0.05),
            (0.8, 64, 0.8, 0.02),
        ] {
            let sampler = Sampler::new(
                Some(temperature),
                0,
                None,
                None,
                None,
                None,
                None,
                top_k,
                top_p,
                min_p,
                HashMap::new(),
                vec![],
            )
            .unwrap();
            let logits = Tensor::from_vec(row.clone(), (1, VOCAB), &vk).unwrap();
            let packed = inference_tensor::vulkan::ranked_top_k(&logits, temperature).unwrap();
            let host = packed.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let support = super::ranked_support(
                &host,
                (1.0 / temperature) as f32,
                top_k,
                top_p as f32,
                min_p as f32,
            )
            .expect("the support fits K");
            let total: f32 = support.sampling.iter().sum();
            let want: Vec<f32> = support.sampling.iter().map(|p| p / total).collect();
            for uniform in [0.0f32, 0.13, 0.5, 0.87, 0.999] {
                let params = sampler.ranked_draw_params(uniform);
                let params = Tensor::from_vec(params.to_vec(), (1, 5), &vk).unwrap();
                let (ids, probs, token) =
                    inference_tensor::vulkan::ranked_draw(&packed, &params).unwrap();
                let ids = ids.flatten_all().unwrap().to_vec1::<u32>().unwrap();
                let probs = probs.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let token = token.to_vec1::<u32>().unwrap()[0];
                let filters = (temperature, top_k, top_p, min_p);
                assert_eq!(ids[..want.len()], support.tokens[..], "{filters:?}");
                for (i, (g, w)) in probs.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() < 1e-5, "{filters:?} entry {i}: {g} vs {w}");
                }
                assert!(probs[want.len()..].iter().all(|&p| p == 0.0), "{filters:?}");
                let mut acc = 0.0f32;
                let expected = want
                    .iter()
                    .position(|&p| {
                        acc += p;
                        p > 0.0 && uniform < acc
                    })
                    .unwrap_or_else(|| want.iter().rposition(|&p| p > 0.0).unwrap());
                assert_eq!(token, support.tokens[expected], "{filters:?} at {uniform}");
            }
        }
    }

    // rows drawn in one dispatch each keep their own filters and uniform, as an MTP step's drafts do
    #[test]
    fn a_vulkan_ranked_draw_keeps_each_row_apart() {
        use super::Sampler;
        let Ok(vk) = Device::new_vulkan(0) else {
            return;
        };
        const VOCAB: usize = 4096;
        const TEMPERATURE: f64 = 0.8;
        // (top-k, top-p, min-p, uniform) per row
        let rows = [
            (0, 0.95, 0.0, 0.31f32),
            (40, 1.0, 0.0, 0.77),
            (64, 0.8, 0.02, 0.05),
            (0, 1.0, 0.05, 0.999),
        ];
        let logits: Vec<f32> = (0..rows.len())
            .flat_map(|r| {
                (0..VOCAB).map(move |i| -0.05 * ((i * (7919 + 2 * r)) % VOCAB) as f32 + 6.0)
            })
            .collect();
        let logits = Tensor::from_vec(logits, (rows.len(), VOCAB), &vk).unwrap();
        let packed = inference_tensor::vulkan::ranked_top_k(&logits, TEMPERATURE).unwrap();
        let host = packed.to_vec2::<f32>().unwrap();
        let params: Vec<u32> = rows
            .iter()
            .flat_map(|&(top_k, top_p, min_p, uniform)| {
                let sampler = Sampler::new(
                    Some(TEMPERATURE),
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    top_k,
                    top_p,
                    min_p,
                    HashMap::new(),
                    vec![],
                )
                .unwrap();
                sampler.ranked_draw_params(uniform)
            })
            .collect();
        let params = Tensor::from_vec(
            params,
            (
                rows.len(),
                inference_tensor::vulkan::RANKED_DRAW_PARAM_WORDS,
            ),
            &vk,
        )
        .unwrap();
        let (ids, probs, tokens) = inference_tensor::vulkan::ranked_draw(&packed, &params).unwrap();
        let (ids, probs) = (
            ids.to_vec2::<u32>().unwrap(),
            probs.to_vec2::<f32>().unwrap(),
        );
        let tokens = tokens.to_vec1::<u32>().unwrap();
        for (r, &(top_k, top_p, min_p, uniform)) in rows.iter().enumerate() {
            let support = super::ranked_support(
                &host[r],
                (1.0 / TEMPERATURE) as f32,
                top_k,
                top_p as f32,
                min_p as f32,
            )
            .expect("the support fits K");
            let total: f32 = support.sampling.iter().sum();
            let want: Vec<f32> = support.sampling.iter().map(|p| p / total).collect();
            assert_eq!(ids[r][..want.len()], support.tokens[..], "row {r}");
            for (i, (g, w)) in probs[r].iter().zip(&want).enumerate() {
                assert!((g - w).abs() < 1e-5, "row {r} entry {i}: {g} vs {w}");
            }
            let mut acc = 0.0f32;
            let expected = want
                .iter()
                .position(|&p| {
                    acc += p;
                    p > 0.0 && uniform < acc
                })
                .unwrap_or_else(|| want.iter().rposition(|&p| p > 0.0).unwrap());
            assert_eq!(tokens[r], support.tokens[expected], "row {r}");
        }
    }

    // a Vulkan step's rows ranked together give each row the CPU's speculative probabilities
    #[test]
    fn vulkan_ranked_speculative_rows_match_the_cpu() {
        use super::Sampler;
        let Ok(vk) = Device::new_vulkan(0) else {
            return;
        };
        const VOCAB: usize = 2048;
        let rows: Vec<f32> = (0..3 * VOCAB)
            .map(|i| -0.15 * ((i * 7919) % VOCAB) as f32 + (i / VOCAB) as f32 * 0.3)
            .collect();
        let sampler = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            0,
            0.95,
            0.0,
            HashMap::new(),
            vec![],
        )
        .unwrap();
        let base = Tensor::from_vec(rows, (1, 3, VOCAB), &Device::Cpu).unwrap();
        for dtype in [
            inference_tensor::DType::F32,
            inference_tensor::DType::BF16,
            inference_tensor::DType::F16,
        ] {
            let typed = base.to_dtype(dtype).unwrap();
            let cpu_f32 = typed
                .to_dtype(inference_tensor::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let logits = typed.to_device(&vk).unwrap();
            let ranked = sampler
                .ranked_speculative_rows(&logits, &[0], &[], 1)
                .unwrap()
                .expect("the nuclei fit");
            for (r, row) in ranked.iter().enumerate() {
                let cpu = Tensor::new(&cpu_f32[r * VOCAB..(r + 1) * VOCAB], &Device::Cpu).unwrap();
                let want = sampler.speculative_target_probs(cpu, &[0], 1).unwrap();
                let got = row.dense(VOCAB);
                for (g, w) in got.sampling.iter().zip(&want.sampling) {
                    assert!((g - w).abs() < 1e-5, "{dtype:?} row {r}: {g} vs {w}");
                }
            }
        }
    }

    // penalties and bias on the device, row by row over the context and the drafts before it, as the CPU applies them
    #[test]
    fn vulkan_penalties_rank_as_the_cpu_does() {
        use super::Sampler;
        let Ok(vk) = Device::new_vulkan(0) else {
            return;
        };
        const VOCAB: usize = 2048;
        let rows: Vec<f32> = (0..3 * VOCAB)
            .map(|i| -0.15 * ((i * 7919) % VOCAB) as f32 + 4.0 - (i / VOCAB) as f32 * 0.2)
            .collect();
        // the row's likeliest tokens, so the penalties move the nucleus
        let top = |r: usize| {
            (0..VOCAB)
                .max_by(|&a, &b| rows[r * VOCAB + a].total_cmp(&rows[r * VOCAB + b]))
                .unwrap() as u32
        };
        let context = vec![top(0), 5, top(1), 9, top(0), 300, top(2)];
        let drafts = [top(1), top(2)];
        let prompt_len = 3;
        let bias = HashMap::from([(top(2), -1.5f32), (17, 2.0)]);
        let sampler = Sampler::new(
            Some(0.8),
            0,
            None,
            Some(0.2),
            Some(0.3),
            Some(1.3),
            None,
            0,
            0.95,
            0.0,
            bias,
            vec![],
        )
        .unwrap();
        let base = Tensor::from_vec(rows, (1, 3, VOCAB), &Device::Cpu).unwrap();
        for dtype in [
            inference_tensor::DType::F32,
            inference_tensor::DType::BF16,
            inference_tensor::DType::F16,
        ] {
            let typed = base.to_dtype(dtype).unwrap();
            let cpu_f32 = typed
                .to_dtype(inference_tensor::DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let logits = typed.to_device(&vk).unwrap();
            let ranked = sampler
                .ranked_speculative_rows(&logits, &context, &drafts, prompt_len)
                .unwrap()
                .expect("the nuclei fit");
            for (r, row) in ranked.iter().enumerate() {
                let mut row_context = context.clone();
                row_context.extend_from_slice(&drafts[..r]);
                let cpu = Tensor::new(&cpu_f32[r * VOCAB..(r + 1) * VOCAB], &Device::Cpu).unwrap();
                let want = sampler
                    .speculative_target_probs(cpu, &row_context, prompt_len)
                    .unwrap();
                let got = row.dense(VOCAB);
                for (i, (g, w)) in got.sampling.iter().zip(&want.sampling).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-5,
                        "{dtype:?} row {r} token {i}: {g} vs {w}"
                    );
                }
            }
        }
    }
}
