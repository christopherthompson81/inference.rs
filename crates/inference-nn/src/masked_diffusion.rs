//! Masked-diffusion text generation (LLaDA, LLaDA-MoE, Dream, RND1): masks after the prompt are replaced by tokens over
//! several bidirectional passes, without a KV cache.
// https://github.com/ML-GSAI/LLaDA/blob/main/generate.py
// https://huggingface.co/Dream-org/Dream-v0-Instruct-7B/blob/main/generation_utils.py
// https://github.com/RadicalNumerics/RND1/blob/main/rnd/sampling.py

use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use inference_tensor::nn::ops::log_softmax;
use inference_tensor::{D, DType, Device, Result, Tensor};
use rand::distr::{Distribution, StandardUniform};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;
use rayon::prelude::*;

use crate::amoe::AnyMoeBaseModelMixin;
use crate::decoder::{AttentionBlock, CausalLm, Ffn, LayerAttention, LayerFfn};
use crate::kv_cache::EitherCache;
use crate::model::{
    BLOCK_PADDING, BlockDenoisingProgressEmitter, DenoiserSampling, IsqModel, ModelForwardContext,
    NormalModel, SequenceRow,
};
use crate::paged_attention::{ModelConfigLike, ModelConfigMetadata};
use crate::sampler::Sampler;
use crate::speculative::SpeculativeTargetMixin;

const LLADA_CANVAS: usize = 128;
const LLADA_BLOCK: usize = 32;
const DREAM_CANVAS: usize = 512;
const DREAM_STEPS: usize = 512;
const DREAM_EPS: f32 = 1e-3;
const RND1_CANVAS: usize = 256;
const RND1_STEPS: usize = 256;

/// How Dream picks the masks a step replaces (`alg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum DreamAlgorithm {
    /// Each at random
    #[default]
    Origin,
    /// Those whose token is the most probable
    MaskgitPlus,
    /// Those whose token is the furthest ahead of the next one
    TopkMargin,
    /// Those with the lowest entropy
    Entropy,
}

/// How LLaDA picks them (`remasking`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum LladaRemasking {
    #[default]
    LowConfidence,
    Random,
}

/// A family's denoising schedule.
#[derive(Debug, Clone, PartialEq)]
pub enum DenoisingSchedule {
    /// One block of the canvas after another, the masks spread evenly over the block's steps
    Llada {
        block_length: usize,
        steps_per_block: usize,
        cfg_scale: f64,
        remasking: LladaRemasking,
    },
    /// The whole canvas over timesteps from 1 to `eps`
    Dream {
        steps: usize,
        eps: f32,
        algorithm: DreamAlgorithm,
        algorithm_temperature: Option<f32>,
    },
    /// The whole canvas, the masks with the highest entropy last
    Rnd1 { steps: usize },
}

#[derive(inference_json::FromJson)]
struct RawGenerationConfig {
    steps: Option<usize>,
    gen_length: Option<usize>,
    block_length: Option<usize>,
    cfg_scale: Option<f64>,
    remasking: Option<LladaRemasking>,
    eps: Option<f64>,
    alg: Option<DreamAlgorithm>,
    alg_temp: Option<f64>,
}

impl DenoisingSchedule {
    pub fn llada() -> Self {
        Self::Llada {
            block_length: LLADA_BLOCK,
            steps_per_block: LLADA_BLOCK,
            cfg_scale: 0.0,
            remasking: LladaRemasking::default(),
        }
    }

    pub fn dream() -> Self {
        Self::Dream {
            steps: DREAM_STEPS,
            eps: DREAM_EPS,
            algorithm: DreamAlgorithm::default(),
            algorithm_temperature: None,
        }
    }

    pub fn rnd1(steps: Option<usize>) -> Self {
        Self::Rnd1 {
            steps: steps.unwrap_or(RND1_STEPS).max(1),
        }
    }

    /// The masks a request that names no length gets at a time.
    fn default_canvas(&self) -> usize {
        match self {
            Self::Llada { .. } => LLADA_CANVAS,
            Self::Dream { .. } => DREAM_CANVAS,
            Self::Rnd1 { .. } => RND1_CANVAS,
        }
    }

    /// This schedule with what `generation_config.json` sets.
    #[allow(clippy::cast_possible_truncation)]
    fn configured(&self, generation_config: &str) -> Self {
        let Ok(raw) = serde_json::from_str::<RawGenerationConfig>(generation_config) else {
            return self.clone();
        };
        match self.clone() {
            Self::Llada {
                block_length,
                steps_per_block,
                cfg_scale,
                remasking,
            } => {
                let block_length = raw.block_length.unwrap_or(block_length).max(1);
                let blocks = raw
                    .gen_length
                    .unwrap_or(LLADA_CANVAS)
                    .div_ceil(block_length);
                Self::Llada {
                    block_length,
                    steps_per_block: raw
                        .steps
                        .map_or(steps_per_block, |steps| steps / blocks.max(1))
                        .max(1),
                    cfg_scale: raw.cfg_scale.unwrap_or(cfg_scale),
                    remasking: raw.remasking.unwrap_or(remasking),
                }
            }
            Self::Dream {
                steps,
                eps,
                algorithm,
                algorithm_temperature,
            } => Self::Dream {
                steps: raw.steps.unwrap_or(steps).max(1),
                eps: raw.eps.map_or(eps, |eps| eps as f32),
                algorithm: raw.alg.unwrap_or(algorithm),
                algorithm_temperature: raw
                    .alg_temp
                    .map(|temperature| temperature as f32)
                    .or(algorithm_temperature),
            },
            schedule @ Self::Rnd1 { .. } => schedule,
        }
    }

    fn filters_top_p_first(&self) -> bool {
        matches!(self, Self::Dream { .. })
    }

    fn reads_margins(&self) -> bool {
        matches!(
            self,
            Self::Dream {
                algorithm: DreamAlgorithm::TopkMargin,
                ..
            }
        )
    }
}

/// What a masked-diffusion family adds to its decoder.
#[derive(Debug, Clone)]
pub struct MaskedDiffusionSpec {
    pub mask_token_id: u32,
    /// The logits at `i - 1` are token `i`'s, as an autoregressive model's are.
    pub shift_logits: bool,
    pub schedule: DenoisingSchedule,
    /// A token the model sees after the canvas, in the last of the request's positions (RND1).
    pub closing_token: Option<u32>,
}

/// A position's token and what a schedule may rank it by.
#[derive(Clone, Copy, Debug, Default)]
struct Choice {
    token: u32,
    /// The token's probability by the model, whatever the request's temperature and filters
    model_probability: f32,
    /// The rest are of the distribution the token was drawn from
    probability: f32,
    margin: f32,
    entropy: f32,
}

fn below_to_none(logits: &mut [f32], threshold: f32) {
    for logit in logits {
        if *logit < threshold {
            *logit = f32::NEG_INFINITY;
        }
    }
}

fn keep_top_k(logits: &mut [f32], k: usize) {
    if k == 0 || k >= logits.len() {
        return;
    }
    let mut ranked = logits.to_vec();
    let (_, kth, _) = ranked.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let kth = *kth;
    below_to_none(logits, kth);
}

/// Keeps the most probable tokens up to the one that takes their sum past `p`.
fn keep_top_p(logits: &mut [f32], p: f64) {
    if p <= 0.0 || p >= 1.0 {
        return;
    }
    #[derive(PartialEq)]
    struct Logit(f32);
    impl Eq for Logit {}
    impl Ord for Logit {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&other.0)
        }
    }
    impl PartialOrd for Logit {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    let (max, total) = softmax_terms(logits);
    let mut ranked: BinaryHeap<Logit> = logits.iter().copied().map(Logit).collect();
    let (mut kept, mut threshold) = (0f64, max);
    while kept <= p
        && let Some(Logit(logit)) = ranked.pop()
    {
        kept += f64::from((logit - max).exp()) / total;
        threshold = logit;
    }
    below_to_none(logits, threshold);
}

#[allow(clippy::cast_possible_truncation)]
fn keep_min_p(logits: &mut [f32], min_p: f64) {
    if min_p <= 0.0 {
        return;
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    below_to_none(logits, max + min_p.ln() as f32);
}

/// The largest logit, and the sum of every token's probability relative to it.
fn softmax_terms(logits: &[f32]) -> (f32, f64) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let total = logits.iter().map(|l| f64::from((l - max).exp())).sum();
    (max, total)
}

/// Draws one position's token with `uniform` in `[0, 1)`; the likeliest one without a temperature.
#[allow(clippy::cast_possible_truncation)]
fn choose(logits: &[f32], sampler: &Sampler, top_p_first: bool, uniform: f64) -> Choice {
    let mut kept = logits.to_vec();
    if let Some(temperature) = sampler.temperature() {
        let scale = (1.0 / temperature) as f32;
        kept.iter_mut().for_each(|logit| *logit *= scale);
    }
    let top_k = |kept: &mut [f32]| keep_top_k(kept, sampler.top_k().unwrap_or(0));
    let top_p = |kept: &mut [f32]| keep_top_p(kept, sampler.top_p());
    if top_p_first {
        top_p(&mut kept);
        top_k(&mut kept);
    } else {
        top_k(&mut kept);
        top_p(&mut kept);
    }
    keep_min_p(&mut kept, sampler.min_p());

    let (max, total) = softmax_terms(&kept);
    let (mut best, mut second) = ((0, f32::NEG_INFINITY), f32::NEG_INFINITY);
    let (mut drawn, mut passed, mut entropy) = (None, 0f64, 0f64);
    let target = uniform * total;
    for (token, &logit) in kept.iter().enumerate() {
        if logit > best.1 {
            second = best.1;
            best = (token, logit);
        } else if logit > second {
            second = logit;
        }
        if logit == f32::NEG_INFINITY {
            continue;
        }
        let weight = f64::from((logit - max).exp());
        passed += weight;
        if drawn.is_none() && passed > target {
            drawn = Some(token);
        }
        let probability = weight / total;
        if probability > 0.0 {
            entropy -= probability * probability.ln();
        }
    }
    let token = match sampler.temperature() {
        Some(_) => drawn.unwrap_or(best.0),
        None => best.0,
    };
    let (model_max, model_total) = softmax_terms(logits);
    let probability = |logit: f32| (f64::from((logit - max).exp()) / total) as f32;
    Choice {
        token: token as u32,
        model_probability: (f64::from((logits[token] - model_max).exp()) / model_total) as f32,
        probability: probability(kept[token]),
        margin: probability(best.1) - probability(second),
        entropy: entropy as f32,
    }
}

fn is_unfiltered_argmax(sampler: &Sampler) -> bool {
    let whole = |share: f64| share <= 0.0 || share >= 1.0;
    sampler.is_argmax()
        && sampler.top_k().is_none()
        && whole(sampler.top_p())
        && sampler.min_p() <= 0.0
}

/// The likeliest token of each `[positions, vocab]` row, on the logits' device.
fn choose_greedy(logits: &Tensor) -> Result<Vec<Choice>> {
    let log_probs = log_softmax(logits, D::Minus1)?;
    let probs = log_probs.exp()?;
    let tokens = logits.argmax(D::Minus1)?.to_dtype(DType::U32)?;
    let probability = probs
        .gather(&tokens.unsqueeze(1)?, 1)?
        .squeeze(1)?
        .to_vec1::<f32>()?;
    // a probability that rounds to zero has a finite logarithm, so the product is zero too
    let entropy = (&probs * &log_probs)?
        .sum(D::Minus1)?
        .neg()?
        .to_vec1::<f32>()?;
    Ok(tokens
        .to_vec1::<u32>()?
        .into_iter()
        .zip(probability.into_iter().zip(entropy))
        .map(|(token, (probability, entropy))| Choice {
            token,
            model_probability: probability,
            probability,
            margin: 0.0,
            entropy,
        })
        .collect())
}

/// One sequence's canvas as it is denoised.
struct Canvas {
    /// The prompt and what was generated before, the canvas, then the closing token
    tokens: Vec<u32>,
    prompt_len: usize,
    /// The masks this call replaces: the canvas, or its first block
    span: Range<usize>,
    /// The masks `span` started with
    masks: usize,
    step: usize,
    total_steps: usize,
    sampler: Arc<Sampler>,
    rng: Arc<Mutex<Isaac64Rng>>,
    progress: Option<BlockDenoisingProgressEmitter>,
}

impl Canvas {
    fn new(
        row: &SequenceRow,
        spec: &MaskedDiffusionSpec,
        schedule: &DenoisingSchedule,
        max_seq_len: usize,
    ) -> Result<Self> {
        let start = row.tokens.len();
        let closing = usize::from(spec.closing_token.is_some());
        let room = max_seq_len.saturating_sub(start + closing);
        let default_canvas = schedule.default_canvas();
        let wanted = match row.remaining {
            // the closing token takes one of the request's positions
            Some(remaining) => remaining.saturating_sub(closing).max(1),
            None => default_canvas - (start - row.prompt_len) % default_canvas,
        };
        let (length, returned) = match schedule {
            DenoisingSchedule::Llada { block_length, .. } => {
                let length = wanted.next_multiple_of(*block_length).min(room);
                (length, length.min(*block_length))
            }
            _ => (wanted.min(room), wanted.min(room)),
        };
        if length == 0 {
            inference_tensor::bail!(
                "a sequence of {start} tokens leaves no room to generate in a context of {max_seq_len}"
            );
        }
        let mut tokens = row.tokens.clone();
        tokens.resize(start + length, spec.mask_token_id);
        tokens.extend(spec.closing_token);
        let rng = row
            .rng
            .clone()
            .unwrap_or_else(|| Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(rand::random()))));
        Ok(Self {
            tokens,
            prompt_len: row.prompt_len,
            span: start..start + returned,
            masks: returned,
            step: 0,
            total_steps: match schedule {
                DenoisingSchedule::Llada {
                    steps_per_block, ..
                } => *steps_per_block,
                DenoisingSchedule::Dream { steps, .. } | DenoisingSchedule::Rnd1 { steps } => {
                    *steps
                }
            },
            sampler: row.sampler.clone(),
            rng,
            progress: row.progress.clone(),
        })
    }

    fn uniform<T>(&self) -> T
    where
        StandardUniform: Distribution<T>,
    {
        self.rng
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .random()
    }

    fn masked(&self, mask: u32) -> Vec<usize> {
        self.span
            .clone()
            .filter(|&position| self.tokens[position] == mask)
            .collect()
    }

    /// How many of the `masked` positions this step replaces, `None` for each at random by the given probability.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    fn quota(&self, schedule: &DenoisingSchedule, masked: usize) -> StepQuota {
        let last = self.step + 1 >= self.total_steps;
        match schedule {
            DenoisingSchedule::Llada {
                steps_per_block, ..
            } => StepQuota::Best(
                self.masks / steps_per_block
                    + usize::from(self.step < self.masks % steps_per_block),
            ),
            DenoisingSchedule::Dream {
                steps,
                eps,
                algorithm,
                ..
            } => {
                let time = |step: usize| 1.0 + (eps - 1.0) * step as f32 / *steps as f32;
                let share = 1.0 - time(self.step + 1) / time(self.step);
                match algorithm {
                    _ if last => StepQuota::Best(masked),
                    DreamAlgorithm::Origin => StepQuota::Each(share),
                    _ => StepQuota::Best((masked as f32 * share) as usize),
                }
            }
            DenoisingSchedule::Rnd1 { steps } => {
                let left = (steps - 1).saturating_sub(self.step);
                let stay = (self.masks as f32 * (left as f64 / *steps as f64) as f32) as usize;
                StepQuota::Best(masked.saturating_sub(stay))
            }
        }
    }

    /// The positions whose logits the next step needs and how many of them it replaces; `None` when no mask is left.
    /// A step that replaces none needs no pass, since the model would see the same tokens again.
    fn next(&mut self, schedule: &DenoisingSchedule, mask: u32) -> Option<(Vec<usize>, usize)> {
        while self.step < self.total_steps {
            let masked = self.masked(mask);
            if masked.is_empty() {
                return None;
            }
            let quota = self.quota(schedule, masked.len());
            self.step += 1;
            let (positions, count) = match quota {
                StepQuota::Best(count) => (masked, count),
                StepQuota::Each(share) => {
                    let picked: Vec<usize> = masked
                        .into_iter()
                        .filter(|_| self.uniform::<f32>() < share)
                        .collect();
                    let count = picked.len();
                    (picked, count)
                }
            };
            if count > 0 {
                return Some((positions, count));
            }
        }
        None
    }

    fn apply(
        &mut self,
        schedule: &DenoisingSchedule,
        positions: &[usize],
        count: usize,
        choices: &[Choice],
    ) {
        let mut ranked: Vec<(f32, usize, u32)> = positions
            .iter()
            .zip(choices)
            .map(|(&position, choice)| {
                let score = match schedule {
                    DenoisingSchedule::Llada { remasking, .. } => match remasking {
                        LladaRemasking::LowConfidence => choice.model_probability,
                        LladaRemasking::Random => self.uniform(),
                    },
                    DenoisingSchedule::Dream {
                        algorithm,
                        algorithm_temperature,
                        ..
                    } => {
                        let score = match algorithm {
                            DreamAlgorithm::Origin | DreamAlgorithm::MaskgitPlus => {
                                choice.probability
                            }
                            DreamAlgorithm::TopkMargin => choice.margin,
                            DreamAlgorithm::Entropy => -choice.entropy,
                        };
                        match algorithm_temperature {
                            // the first `count` of these are a draw without replacement from the scores' softmax
                            Some(temperature) if *temperature > 0.0 => {
                                let uniform: f32 = self.uniform();
                                score / temperature - (-uniform.max(f32::MIN_POSITIVE).ln()).ln()
                            }
                            _ => score,
                        }
                    }
                    DenoisingSchedule::Rnd1 { .. } => -choice.entropy,
                };
                (score, position, choice.token)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, position, token) in ranked.into_iter().take(count) {
            self.tokens[position] = token;
        }
    }

    fn report(&self, finished: bool) {
        if let Some(progress) = &self.progress {
            progress.emit(
                self.step,
                self.total_steps,
                &self.tokens[self.span.clone()],
                finished,
                finished,
            );
        }
    }
}

enum StepQuota {
    /// The best-ranked ones
    Best(usize),
    /// Each with this probability
    Each(f32),
}

/// A pass over `[rows, tokens]` ids, giving `[1, positions, vocab]` logits at the given places of the flattened batch.
type Pass<'a> = &'a mut dyn FnMut(&Tensor, &Tensor) -> Result<Tensor>;

/// Denoises each row's next tokens. Rows of one length share a pass; a row's result does not depend on the others.
pub fn denoise(
    rows: &[SequenceRow],
    spec: &MaskedDiffusionSpec,
    schedule: &DenoisingSchedule,
    max_seq_len: usize,
    device: &Device,
    pass: Pass<'_>,
) -> Result<Vec<Vec<u32>>> {
    let mask = spec.mask_token_id;
    let guidance = match schedule {
        DenoisingSchedule::Llada { cfg_scale, .. } if *cfg_scale > 0.0 => Some(*cfg_scale),
        _ => None,
    };
    let mut canvases = rows
        .iter()
        .map(|row| Canvas::new(row, spec, schedule, max_seq_len))
        .collect::<Result<Vec<_>>>()?;
    loop {
        let mut by_length = BTreeMap::<usize, Vec<(usize, Vec<usize>, usize)>>::new();
        for (index, canvas) in canvases.iter_mut().enumerate() {
            if let Some((positions, count)) = canvas.next(schedule, mask) {
                by_length
                    .entry(canvas.tokens.len())
                    .or_default()
                    .push((index, positions, count));
            }
        }
        if by_length.is_empty() {
            break;
        }
        for (length, group) in by_length {
            let mut ids = Vec::with_capacity(group.len() * length);
            for (index, ..) in &group {
                ids.extend(&canvases[*index].tokens);
            }
            let places = group
                .iter()
                .enumerate()
                .flat_map(|(row, (_, positions, _))| {
                    positions.iter().map(move |position| {
                        position - usize::from(spec.shift_logits) + row * length
                    })
                })
                .map(|place| u32::try_from(place).map_err(inference_tensor::Error::wrap))
                .collect::<Result<Vec<_>>>()?;
            let count = places.len();
            let places = Tensor::from_vec(places, count, device)?;
            let mut run = |ids: Vec<u32>| -> Result<Tensor> {
                let ids = Tensor::from_vec(ids, (group.len(), length), device)?;
                pass(&ids, &places)?.squeeze(0)?.to_dtype(DType::F32)
            };
            let logits = match guidance {
                None => run(ids)?,
                Some(scale) => {
                    let mut without_prompt = ids.clone();
                    for (row, (index, ..)) in without_prompt.chunks_mut(length).zip(&group) {
                        row[..canvases[*index].prompt_len].fill(mask);
                    }
                    let guided = run(ids)?;
                    let unguided = run(without_prompt)?;
                    (&unguided + ((&guided - &unguided)? * (scale + 1.0))?)?
                }
            };
            let mut first = 0;
            for (index, positions, count) in group {
                let canvas = &mut canvases[index];
                let logits = logits.narrow(0, first, positions.len())?;
                first += positions.len();
                let choices = if is_unfiltered_argmax(&canvas.sampler) && !schedule.reads_margins()
                {
                    choose_greedy(&logits)?
                } else {
                    let draws: Vec<f64> = positions.iter().map(|_| canvas.uniform()).collect();
                    let sampler = &canvas.sampler;
                    logits
                        .to_vec2::<f32>()?
                        .into_par_iter()
                        .zip(draws)
                        .map(|(row, draw)| {
                            choose(&row, sampler, schedule.filters_top_p_first(), draw)
                        })
                        .collect()
                };
                canvas.apply(schedule, &positions, count, &choices);
                canvas.report(false);
            }
        }
    }
    Ok(canvases
        .into_iter()
        .map(|canvas| {
            canvas.report(true);
            let mut block = canvas.tokens[canvas.span].to_vec();
            // the closing token ends the request as it ended the text the model saw
            block.extend(spec.closing_token);
            block
        })
        .collect())
}

/// The blocks as `[rows, longest]` ids.
fn padded(blocks: &[Vec<u32>]) -> Result<Tensor> {
    let longest = blocks.iter().map(Vec::len).max().unwrap_or(0);
    let mut ids = Vec::with_capacity(blocks.len() * longest);
    for block in blocks {
        ids.extend(block);
        ids.resize(ids.len() + longest - block.len(), BLOCK_PADDING);
    }
    Tensor::from_vec(ids, (blocks.len(), longest), &Device::Cpu)
}

/// A decoder run as a masked-diffusion model.
pub struct MaskedDiffusionLm<A = AttentionBlock, F = Ffn> {
    inner: CausalLm<A, F>,
    spec: MaskedDiffusionSpec,
    schedule: RwLock<DenoisingSchedule>,
    last_denoise_time: Mutex<Option<Duration>>,
}

impl<A, F> MaskedDiffusionLm<A, F> {
    pub fn new(inner: CausalLm<A, F>, spec: MaskedDiffusionSpec) -> Self {
        Self {
            inner,
            schedule: RwLock::new(spec.schedule.clone()),
            spec,
            last_denoise_time: Mutex::new(None),
        }
    }
}

impl<A: LayerAttention, F: LayerFfn> MaskedDiffusionLm<A, F> {
    /// The logits `(1, places, vocab)` at `places` of the flattened `[rows, tokens]` ids.
    pub fn logits(&self, ids: &Tensor, places: &Tensor) -> Result<Tensor> {
        self.inner.bidirectional_logits(ids, places)
    }
}

impl<A: LayerAttention, F: LayerFfn> IsqModel for MaskedDiffusionLm<A, F> {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.inner.residual_tensors()
    }

    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        self.inner.residual_tensors_moe_experts_only()
    }
}

impl<A: LayerAttention, F: LayerFfn> AnyMoeBaseModelMixin for MaskedDiffusionLm<A, F> {}

impl<A: LayerAttention, F: LayerFfn> SpeculativeTargetMixin for MaskedDiffusionLm<A, F> {}

impl<A: LayerAttention, F: LayerFfn> NormalModel for MaskedDiffusionLm<A, F> {
    fn forward(&self, _input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let schedule = self
            .schedule
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let start = Instant::now();
        let blocks = denoise(
            ctx.sequence_rows(),
            &self.spec,
            &schedule,
            self.inner.max_seq_len(),
            self.inner.device(),
            &mut |ids, places| self.logits(ids, places),
        )?;
        *self
            .last_denoise_time
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(start.elapsed());
        padded(&blocks)
    }

    fn device(&self) -> &Device {
        self.inner.device()
    }

    fn cache(&self) -> &EitherCache {
        self.inner.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        self.inner.config()
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.inner.model_config()
    }

    fn bidirectional_prompt(&self) -> bool {
        true
    }

    fn reads_sequence_rows(&self) -> bool {
        true
    }

    fn is_block_diffusion(&self) -> bool {
        true
    }

    fn denoiser_sampling(&self) -> Option<DenoiserSampling> {
        Some(DenoiserSampling::EachToken)
    }

    fn configure_block_diffusion(&self, generation_config_json: &str) {
        *self
            .schedule
            .write()
            .unwrap_or_else(PoisonError::into_inner) =
            self.spec.schedule.configured(generation_config_json);
    }

    fn take_block_denoise_time(&self) -> Option<Duration> {
        self.last_denoise_time
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: u32 = 9;
    const VOCAB: usize = 12;
    /// The token probabilities with top-p before top-k (Dream) and after it (RND1)
    const FILTERED: [(bool, [f32; 6]); 2] = [
        (true, [0.525_447, 0.281_252, 0.193_301, 0.0, 0.0, 0.0]),
        (false, [0.651_355, 0.348_645, 0.0, 0.0, 0.0, 0.0]),
    ];

    fn sampler(temperature: Option<f64>, top_k: i64, top_p: f64) -> Arc<Sampler> {
        Arc::new(
            Sampler::new(
                temperature,
                0,
                None,
                None,
                None,
                None,
                None,
                top_k,
                top_p,
                0.0,
                std::collections::HashMap::new(),
                Vec::new(),
            )
            .unwrap(),
        )
    }

    fn row(prompt: &[u32], remaining: Option<usize>) -> SequenceRow {
        SequenceRow {
            tokens: prompt.to_vec(),
            prompt_len: prompt.len(),
            sampler: sampler(None, -1, 1.0),
            rng: Some(Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(3)))),
            remaining,
            progress: None,
        }
    }

    fn spec(schedule: DenoisingSchedule, closing_token: Option<u32>) -> MaskedDiffusionSpec {
        MaskedDiffusionSpec {
            mask_token_id: MASK,
            shift_logits: false,
            schedule,
            closing_token,
        }
    }

    /// Runs `rows` through a model that writes `place % 7` everywhere, and counts its passes.
    fn run(rows: &[SequenceRow], spec: &MaskedDiffusionSpec) -> Result<(Vec<Vec<u32>>, usize)> {
        let mut passes = 0;
        let blocks = denoise(
            rows,
            spec,
            &spec.schedule,
            64,
            &Device::Cpu,
            &mut |_, places| {
                passes += 1;
                let places = places.to_vec1::<u32>()?;
                let mut logits = vec![0f32; places.len() * VOCAB];
                for (row, place) in logits.chunks_mut(VOCAB).zip(&places) {
                    row[*place as usize % 7] = 10.0;
                }
                Tensor::from_vec(logits, (1, places.len(), VOCAB), &Device::Cpu)
            },
        )?;
        Ok((blocks, passes))
    }

    #[test]
    fn a_block_at_a_time_covers_the_requests_length() -> Result<()> {
        let schedule = DenoisingSchedule::Llada {
            block_length: 4,
            steps_per_block: 3,
            cfg_scale: 0.0,
            remasking: LladaRemasking::LowConfidence,
        };
        let (blocks, passes) = run(&[row(&[1, 2], Some(6))], &spec(schedule, None))?;
        assert_eq!(blocks, vec![vec![2, 3, 4, 5]]);
        assert_eq!(passes, 3);
        Ok(())
    }

    #[test]
    fn a_closing_token_takes_the_last_position() -> Result<()> {
        let spec = spec(DenoisingSchedule::rnd1(Some(8)), Some(11));
        let (blocks, _) = run(&[row(&[1, 2], Some(4)), row(&[1], Some(3))], &spec)?;
        assert_eq!(blocks, vec![vec![2, 3, 4, 11], vec![1, 2, 11]]);
        Ok(())
    }

    // 1 - t(i + 1) / t(i) of `torch.linspace(1, 0.001, 9)` for each mask, all of the rest at the last step
    #[test]
    fn dream_replaces_each_mask_with_the_timesteps_share() -> Result<()> {
        let schedule = DenoisingSchedule::Dream {
            steps: 8,
            eps: 1e-3,
            algorithm: DreamAlgorithm::Origin,
            algorithm_temperature: None,
        };
        let canvas = Canvas::new(
            &row(&[1], Some(4)),
            &spec(schedule.clone(), None),
            &schedule,
            64,
        )?;
        let mut shares = Vec::new();
        for step in 0..8 {
            let canvas = Canvas {
                step,
                tokens: canvas.tokens.clone(),
                span: canvas.span.clone(),
                sampler: canvas.sampler.clone(),
                rng: canvas.rng.clone(),
                progress: None,
                ..canvas
            };
            shares.push(match canvas.quota(&schedule, 4) {
                StepQuota::Each(share) => share,
                StepQuota::Best(count) => f32::from(u16::try_from(count).unwrap()),
            });
        }
        let expected = [
            0.124875, 0.142694, 0.166445, 0.199680, 0.249500, 0.332445, 0.498004, 4.0,
        ];
        for (share, expected) in shares.iter().zip(expected) {
            assert!((share - expected).abs() < 1e-5, "{shares:?}");
        }
        Ok(())
    }

    // Dream's and RND1's own filters on these logits at temperature 0.8, as torch computes them
    #[test]
    fn draws_follow_the_references_filtered_distributions() {
        let logits = [2.0f32, 1.5, 1.2, 0.4, -0.3, -1.0];
        let sampler = sampler(Some(0.8), 3, 0.75);
        for (top_p_first, expected) in FILTERED {
            let mut counts = [0u16; 6];
            let draws = 20_000u16;
            for draw in 0..draws {
                let uniform = (f64::from(draw) + 0.5) / f64::from(draws);
                let choice = choose(&logits, &sampler, top_p_first, uniform);
                counts[choice.token as usize] += 1;
                assert!((choice.probability - expected[choice.token as usize]).abs() < 1e-5);
            }
            for (count, expected) in counts.iter().zip(expected) {
                assert!(
                    (f32::from(*count) / f32::from(draws) - expected).abs() < 1e-3,
                    "{counts:?}"
                );
            }
        }
    }
}
