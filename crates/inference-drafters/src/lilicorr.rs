//! LiLiCorr (<https://arxiv.org/abs/2608.20530>): a DFlash block drafter whose drafts are a walk through the lattice of
//! each row's top-k candidates, scored together by a small transformer over all of them. Spec: vLLM's
//! `vllm/model_executor/models/lilicorr.py` (Apache-2.0).

use std::sync::Arc;

use inference_nn::layers::RmsNorm;
use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::dflash::{DFlashSpecificConfig, topk_rows};
use crate::walk::Lattice;

/// The scorer's checkpoint prefix.
pub(crate) const PREFIX: &str = "lilicorr";
/// What its tensors' names start with, which load as stored under a drafter weight type.
pub(crate) const TENSOR_PREFIX: &str = "lilicorr.";
// a candidate's log-probability, probability, log-probability below the top one's, rank fraction and top-1 flag
const FEATURES: usize = 5;
// `torch.nn.LayerNorm`'s default
const FEATURE_NORM_EPS: f64 = 1e-5;

/// Loads the scorer's weight `name` (`[rows, cols]`) in its stored type.
pub(crate) type LoadLinear<'a> = dyn Fn(&str, usize, usize) -> Result<Arc<dyn QuantMethod>> + 'a;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LiLiCorrSpec {
    pub top_k: usize,
    // the draft rows the scorer has embeddings for: a block's rows past its anchor
    slots: usize,
    model_hidden: usize,
    hidden: usize,
    pub layers: usize,
    heads: usize,
    mlp_hidden: usize,
    factor: usize,
    vector_eps: f64,
    logit_scale: f64,
    norm_eps: f64,
}

impl LiLiCorrSpec {
    pub fn from_config(
        cfg: &DFlashSpecificConfig,
        block_size: usize,
        model_hidden: usize,
        norm_eps: f64,
    ) -> Result<Self> {
        fn required<T>(value: Option<T>, name: &str) -> Result<T> {
            value.ok_or_else(|| {
                inference_tensor::Error::msg(format!("the LiLiCorr config has no {name}"))
            })
        }
        if cfg.lilicorr_enabled == Some(false) {
            inference_tensor::bail!("the LiLiCorr checkpoint has lilicorr_enabled off");
        }
        let hidden = cfg.lilicorr_hidden_size.unwrap_or(model_hidden);
        let heads = required(cfg.lilicorr_num_heads, "lilicorr_num_heads")?;
        let top_k = required(cfg.lilicorr_candidate_topk, "lilicorr_candidate_topk")?;
        let mlp_ratio = required(cfg.lilicorr_mlp_ratio, "lilicorr_mlp_ratio")?;
        if heads == 0 || !hidden.is_multiple_of(heads) || top_k == 0 || block_size < 2 {
            inference_tensor::bail!(
                "LiLiCorr geometry is invalid: hidden {hidden}, {heads} heads, top-{top_k}, block {block_size}"
            );
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            clippy::cast_sign_loss
        )]
        let mlp_hidden = (hidden as f64 * mlp_ratio) as usize;
        Ok(Self {
            top_k,
            slots: block_size - 1,
            model_hidden,
            hidden,
            layers: required(cfg.lilicorr_num_layers, "lilicorr_num_layers")?,
            heads,
            mlp_hidden,
            factor: required(cfg.lilicorr_factor_dim, "lilicorr_factor_dim")?,
            vector_eps: required(cfg.lilicorr_vector_eps, "lilicorr_vector_eps")?,
            logit_scale: required(cfg.lilicorr_logit_scale, "lilicorr_logit_scale")?,
            norm_eps,
        })
    }
}

struct Projection {
    linear: Arc<dyn QuantMethod>,
    bias: Tensor,
}

impl Projection {
    fn load(
        vb: &ShardedVarBuilder,
        linear: &LoadLinear<'_>,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        Ok(Self {
            linear: linear(&format!("{name}.weight"), rows, cols)?,
            bias: vb.get(rows, &format!("{name}.bias"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.linear.forward(xs)?;
        ys.broadcast_add(&self.bias.to_dtype(ys.dtype())?)
    }
}

struct Layer {
    attn_norm: RmsNorm,
    // the fused query, key and value projection
    in_proj: Projection,
    out_proj: Projection,
    mlp_norm: RmsNorm,
    up_proj: Projection,
    down_proj: Projection,
}

/// What the scorer reads: the drafting rows' normed hidden `[b, n, H]`, their logits, each sequence's projected context
/// at its last committed row `[b, H]`, and the target's embedding table.
pub(crate) struct ScoreInputs<'a> {
    pub rows: &'a Tensor,
    pub logits: &'a Tensor,
    pub contexts: &'a Tensor,
    pub token_embedding: &'a dyn QuantMethod,
}

/// Sampled drafts `[b, n]` U32, with each row's candidates and their probabilities `[b, n, K]`.
pub(crate) struct SampledDrafts {
    pub tokens: Tensor,
    pub candidate_ids: Tensor,
    pub candidate_probs: Tensor,
}

pub(crate) struct LiLiCorrHead {
    spec: LiLiCorrSpec,
    token_proj: Option<Projection>,
    pass_hidden_proj: Projection,
    context_proj: Projection,
    feature_norm: (Tensor, Tensor),
    feature_up: Projection,
    feature_down: Projection,
    // [slots, 1, hidden] and [K, hidden]
    slot_embedding: Tensor,
    rank_embedding: Tensor,
    // F32 [heads, slots * K, slots * K]
    attention_bias: Tensor,
    layers: Vec<Layer>,
    output_norm: RmsNorm,
    anchor_norm: RmsNorm,
    factor_input_proj: Projection,
    out_head: Projection,
    in_head: Projection,
    anchor_out_head: Projection,
    // F32 [1, 1, K]: each candidate's rank over K - 1, and its top-1 flag
    rank_fraction: Tensor,
    is_top: Tensor,
    // [K, K] upper-triangular ones
    cdf: Tensor,
}

// a learned bias per slot distance, and one between candidates of the same slot
fn attention_bias(vb: &ShardedVarBuilder, spec: &LiLiCorrSpec) -> Result<Tensor> {
    let (slots, k, heads) = (spec.slots, spec.top_k, spec.heads);
    let nodes = slots * k;
    let expanded = vb.pp("attention_bias");
    if expanded.contains_tensor("bias") {
        return expanded
            .get((heads, nodes, nodes), "bias")?
            .to_dtype(DType::F32);
    }
    let host = |t: Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
    let relative = host(vb.get((heads, 2 * slots + 1), "relative_slot_bias")?)?.to_vec2::<f32>()?;
    let same = host(vb.get(heads, "same_slot_bias")?)?.to_vec1::<f32>()?;
    let mut bias = Vec::with_capacity(heads * nodes * nodes);
    for (relative, same) in relative.iter().zip(same) {
        for q in 0..nodes {
            for key in 0..nodes {
                let (q_slot, k_slot) = (q / k, key / k);
                let own = if q_slot == k_slot { same } else { 0.0 };
                bias.push(relative[q_slot + slots - k_slot] + own);
            }
        }
    }
    Tensor::from_vec(bias, (heads, nodes, nodes), vb.device())
}

fn normalize(xs: &Tensor, eps: f64) -> Result<Tensor> {
    let xs = xs.to_dtype(DType::F32)?;
    let norm = xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(eps)?;
    xs.broadcast_div(&norm)
}

/// Rows' top-k logits, best first, and their token ids: F32 and U32 `[rows, k]`.
fn ranked(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        let packed = inference_nn::ops::cuda_topk_ranked_packed_batched(logits, k)?.packed;
        return Ok((
            packed.narrow(1, 0, k)?.contiguous()?,
            packed.narrow(1, k, k)?.contiguous()?.to_dtype(DType::U32)?,
        ));
    }
    let (values, ids) = topk_rows(logits, k)?;
    let shape = (logits.dim(0)?, k);
    Ok((
        Tensor::from_vec(values.concat(), shape, logits.device())?,
        Tensor::from_vec(ids.concat(), shape, logits.device())?,
    ))
}

impl LiLiCorrHead {
    /// `vb` is the scorer's root; `linear` loads its weights, some of which a checkpoint quantizes.
    pub fn load(
        vb: &ShardedVarBuilder,
        spec: LiLiCorrSpec,
        linear: &LoadLinear<'_>,
    ) -> Result<Self> {
        let (hidden, model_hidden, k) = (spec.hidden, spec.model_hidden, spec.top_k);
        let projection =
            |name: &str, rows: usize, cols: usize| Projection::load(vb, linear, name, rows, cols);
        let layers = (0..spec.layers)
            .map(|i| {
                let vb_l = vb.pp("layers").pp(i);
                let name = |name: &str| format!("layers.{i}.{name}");
                Ok(Layer {
                    attn_norm: RmsNorm::new(hidden, spec.norm_eps, vb_l.pp("attn_norm"))?,
                    in_proj: Projection {
                        linear: linear(&name("attn.in_proj_weight"), 3 * hidden, hidden)?,
                        bias: vb_l.pp("attn").get(3 * hidden, "in_proj_bias")?,
                    },
                    out_proj: projection(&name("attn.out_proj"), hidden, hidden)?,
                    mlp_norm: RmsNorm::new(hidden, spec.norm_eps, vb_l.pp("mlp_norm"))?,
                    up_proj: projection(&name("mlp.up_proj"), spec.mlp_hidden, hidden)?,
                    down_proj: projection(&name("mlp.down_proj"), hidden, spec.mlp_hidden)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let feature_norm = vb.pp("feature_norm");
        let device = vb.device();
        #[allow(clippy::cast_precision_loss)]
        let rank_fraction = (0..k)
            .map(|rank| rank as f32 / (k - 1).max(1) as f32)
            .collect::<Vec<_>>();
        let is_top = (0..k)
            .map(|rank| if rank == 0 { 1f32 } else { 0.0 })
            .collect::<Vec<_>>();
        Ok(Self {
            token_proj: (hidden != model_hidden)
                .then(|| projection("token_proj", hidden, model_hidden))
                .transpose()?,
            pass_hidden_proj: projection("pass_hidden_proj", hidden, model_hidden)?,
            context_proj: projection("context_proj", hidden, model_hidden)?,
            feature_norm: (
                feature_norm.get(FEATURES, "weight")?.to_dtype(DType::F32)?,
                feature_norm.get(FEATURES, "bias")?.to_dtype(DType::F32)?,
            ),
            feature_up: projection("feature_mlp.up_proj", hidden, FEATURES)?,
            feature_down: projection("feature_mlp.down_proj", hidden, hidden)?,
            slot_embedding: vb
                .get_unchecked("slot_embedding")?
                .reshape((spec.slots, 1, hidden))?,
            rank_embedding: vb.get_unchecked("rank_embedding")?.reshape((k, hidden))?,
            attention_bias: attention_bias(vb, &spec)?,
            layers,
            output_norm: RmsNorm::new(hidden, spec.norm_eps, vb.pp("output_norm"))?,
            anchor_norm: RmsNorm::new(hidden, spec.norm_eps, vb.pp("anchor_norm"))?,
            factor_input_proj: projection("factor_input_proj", hidden, 3 * hidden)?,
            out_head: projection("out_head", spec.factor, hidden)?,
            in_head: projection("in_head", spec.factor, hidden)?,
            anchor_out_head: projection("anchor_out_head", spec.factor, hidden)?,
            rank_fraction: Tensor::from_vec(rank_fraction, (1, 1, k), device)?,
            is_top: Tensor::from_vec(is_top, (1, 1, k), device)?,
            cdf: Tensor::triu2(k, DType::F32, device)?,
            spec,
        })
    }

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub fn top_k(&self) -> usize {
        self.spec.top_k
    }

    /// Each draft row's candidates `[b, n, K]` U32, best first, and their log-probabilities F32.
    fn candidates(&self, logits: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, n, vocab) = logits.dims3()?;
        let rows = logits.reshape((b * n, vocab))?.contiguous()?;
        let (values, ids) = ranked(&rows, self.spec.top_k)?;
        let rows = rows.to_dtype(DType::F32)?;
        let top = values.narrow(1, 0, 1)?;
        let log_sum = rows
            .broadcast_sub(&top)?
            .exp()?
            .sum_keepdim(1)?
            .log()?
            .add(&top)?;
        let shape = (b, n, self.spec.top_k);
        Ok((
            ids.reshape(shape)?,
            values.broadcast_sub(&log_sum)?.reshape(shape)?,
        ))
    }

    fn attend(&self, layer: &Layer, xs: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let (b, nodes, hidden) = xs.dims3()?;
        let heads = self.spec.heads;
        let head_dim = hidden / heads;
        let qkv = layer
            .in_proj
            .forward(xs)?
            .to_dtype(DType::F32)?
            .reshape((b, nodes, 3, heads, head_dim))?
            .permute((2, 0, 3, 1, 4))?;
        let part = |i: usize| qkv.narrow(0, i, 1)?.squeeze(0)?.contiguous();
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        inference_tensor::nn::ops::softmax_last_dim(&scores.broadcast_add(bias)?)?
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, nodes, hidden))?
            .to_dtype(xs.dtype())
    }

    /// The candidates `[b, n, K]` and the lattice's scores `[b, n, sender, candidate]`, F32.
    pub fn score(&self, inputs: &ScoreInputs<'_>) -> Result<(Tensor, Tensor)> {
        let ScoreInputs {
            rows,
            logits,
            contexts,
            token_embedding,
        } = *inputs;
        let dtype = rows.dtype();
        let (b, n, _) = rows.dims3()?;
        let (k, hidden) = (self.spec.top_k, self.spec.hidden);
        if n > self.spec.slots {
            inference_tensor::bail!(
                "LiLiCorr scores at most {} draft rows, got {n}",
                self.spec.slots
            );
        }
        let nodes = n * k;
        let (ids, log_probs) = self.candidates(logits)?;

        // the table's own rows: a target's embedding norm or scale is not part of what the scorer was trained on
        let mut tokens = token_embedding
            .embedding_forward(&ids.reshape((b, nodes))?, dtype)?
            .to_dtype(dtype)?;
        if let Some(proj) = &self.token_proj {
            tokens = proj.forward(&tokens)?;
        }
        let shape = (b, n, k);
        let features = Tensor::stack(
            &[
                log_probs.clone(),
                log_probs.exp()?,
                log_probs.broadcast_sub(&log_probs.narrow(2, 0, 1)?)?,
                self.rank_fraction.broadcast_as(shape)?.contiguous()?,
                self.is_top.broadcast_as(shape)?.contiguous()?,
            ],
            D::Minus1,
        )?;
        let centered = features.broadcast_sub(&features.mean_keepdim(D::Minus1)?)?;
        let deviation = (centered.sqr()?.mean_keepdim(D::Minus1)? + FEATURE_NORM_EPS)?.sqrt()?;
        let features = centered
            .broadcast_div(&deviation)?
            .broadcast_mul(&self.feature_norm.0)?
            .broadcast_add(&self.feature_norm.1)?
            .reshape((b, nodes, FEATURES))?
            .to_dtype(dtype)?;
        let features = self
            .feature_down
            .forward(&self.feature_up.forward(&features)?.silu()?)?;
        let positions = self
            .slot_embedding
            .narrow(0, 0, n)?
            .broadcast_add(&self.rank_embedding.unsqueeze(0)?)?
            .reshape((1, nodes, hidden))?
            .to_dtype(dtype)?;
        let passes = self
            .pass_hidden_proj
            .forward(rows)?
            .unsqueeze(2)?
            .broadcast_as((b, n, k, hidden))?
            .contiguous()?
            .reshape((b, nodes, hidden))?;
        let mut xs = ((tokens + passes)? + features)?.broadcast_add(&positions)?;

        let bias = self
            .attention_bias
            .narrow(1, 0, nodes)?
            .narrow(2, 0, nodes)?
            .contiguous()?
            .unsqueeze(0)?;
        for layer in &self.layers {
            let attended = self.attend(layer, &layer.attn_norm.forward(&xs)?, &bias)?;
            xs = (xs + layer.out_proj.forward(&attended)?)?;
            let mlp = layer
                .up_proj
                .forward(&layer.mlp_norm.forward(&xs)?)?
                .silu()?;
            xs = (xs + layer.down_proj.forward(&mlp)?)?;
        }
        let xs = self.output_norm.forward(&xs)?;

        let anchor = self
            .context_proj
            .forward(&contexts.to_dtype(dtype)?.unsqueeze(1)?)?;
        let anchor = self.anchor_norm.forward(&anchor)?;
        let anchors = anchor.broadcast_as((b, nodes, hidden))?.contiguous()?;
        let factors = self
            .factor_input_proj
            .forward(&Tensor::cat(&[&xs, &anchors, &(&xs * &anchors)?], 2)?)?
            .silu()?;
        let eps = self.spec.vector_eps;
        let vectors = |head: &Projection, xs: &Tensor| normalize(&head.forward(xs)?, eps);
        // [b, n, K, factor]
        let split = |xs: Tensor| xs.reshape((b, n, k, self.spec.factor));
        let outgoing = split(vectors(&self.out_head, &factors)?)?;
        let incoming = split(vectors(&self.in_head, &factors)?)?;
        // every sender of the first row is the anchor
        let first = vectors(&self.anchor_out_head, &anchor)?
            .unsqueeze(1)?
            .broadcast_as((b, 1, k, self.spec.factor))?
            .contiguous()?;
        let senders = Tensor::cat(&[&first, &outgoing.narrow(1, 0, n - 1)?], 1)?;
        let scores =
            (senders.matmul(&incoming.transpose(2, 3)?.contiguous()?)? * self.spec.logit_scale)?;
        Ok((ids, scores))
    }

    /// Greedy drafts `[b, n]` U32.
    pub fn greedy(&self, inputs: &ScoreInputs<'_>) -> Result<Tensor> {
        let (candidates, scores) = self.score(inputs)?;
        on_walk_device(&candidates, &scores, |lattice| lattice.greedy())
    }

    pub fn sample(
        &self,
        inputs: &ScoreInputs<'_>,
        inverse_temperatures: &Tensor,
        uniforms: &Tensor,
    ) -> Result<SampledDrafts> {
        let (candidates, scores) = self.score(inputs)?;
        let (tokens, probs) = on_walk_device(&candidates, &scores, |lattice| {
            let device = lattice.scores.device();
            lattice.sample(
                &lattice.greedy()?,
                &inverse_temperatures.to_device(device)?,
                &uniforms.to_device(device)?,
                &self.cdf.to_device(device)?,
            )
        })?;
        Ok(SampledDrafts {
            candidate_ids: candidates.to_device(tokens.device())?,
            candidate_probs: probs,
            tokens,
        })
    }
}

// off CUDA the drafts end on the host, so the walk's small steps run there after one readback
fn on_walk_device<T>(
    candidates: &Tensor,
    scores: &Tensor,
    walk: impl FnOnce(&Lattice<'_>) -> Result<T>,
) -> Result<T> {
    if scores.device().is_cuda() {
        return walk(&Lattice { candidates, scores });
    }
    walk(&Lattice {
        candidates: &candidates.to_device(&Device::Cpu)?,
        scores: &scores.to_device(&Device::Cpu)?,
    })
}

#[cfg(test)]
mod tests;
